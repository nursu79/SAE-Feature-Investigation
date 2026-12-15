"""Causal intervention engine (baseline, no_change, ablation, steer_s, steer_2s, matched random controls)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from src.datasets import FEATURE_NAMES
from src.freeze import verify_frozen_config
from src.utils import (
    HOOK_NAME,
    batch_iter,
    cleanup_memory,
    encode_sae,
    get_sae_decoder_dir,
    save_json,
    tokenize_batch,
)


RESULT_COLUMNS = [
    "feature_name",
    "latent_id",
    "prompt_id",
    "split",
    "family",
    "pair_id",
    "label",
    "intervention_pos",
    "prompt_token_len",
    "target_token",
    "contrast_token",
    "target_id",
    "contrast_id",
    "condition",
    "is_random_control",
    "control_seed",
    "activation",
    "strength",
    "perturbation_norm",
    "baseline_logit_diff",
    "logit_diff",
    "delta_logit_diff",
    "baseline_top1_id",
    "intervened_top1_id",
    "top1_changed",
    "kl_div_from_baseline",
]


def _make_unit_random_dir(d_model: int, seed: int) -> torch.Tensor:
    """Draw deterministic r ~ N(0, I) on CPU and normalize to unit L2 norm."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    r = torch.randn(d_model, generator=gen, device="cpu", dtype=torch.float32)
    return r / torch.linalg.vector_norm(r)


def _compute_logit_diff(logits_vec: torch.Tensor, target_id: int | None, contrast_id: int | None) -> float | None:
    if target_id is None or contrast_id is None:
        return None
    return float((logits_vec[target_id] - logits_vec[contrast_id]).item())


def _build_row(
    rec: dict[str, Any],
    latent_id: int,
    condition: str,
    is_random_control: bool,
    control_seed: int | str,
    activation: float,
    strength: float,
    perturbation_norm: float,
    base_diff: float | None,
    curr_diff: float | None,
    base_top1: int,
    curr_top1: int,
    kl_div: float,
) -> dict[str, Any]:
    delta_diff: float | str
    if base_diff is None or curr_diff is None:
        delta_diff = ""
    else:
        delta_diff = round(curr_diff - base_diff, 6)

    return {
        "feature_name": rec["feature_name"],
        "latent_id": int(latent_id),
        "prompt_id": rec["prompt_id"],
        "split": rec["split"],
        "family": rec["family"],
        "pair_id": rec["pair_id"],
        "label": rec["label"],
        "intervention_pos": int(rec["intervention_pos"]),
        "prompt_token_len": int(rec["prompt_token_len"]),
        "target_token": rec["target_token"],
        "contrast_token": rec["contrast_token"],
        "target_id": "" if rec["target_id"] is None else int(rec["target_id"]),
        "contrast_id": "" if rec["contrast_id"] is None else int(rec["contrast_id"]),
        "condition": condition,
        "is_random_control": bool(is_random_control),
        "control_seed": control_seed,
        "activation": round(float(activation), 6),
        "strength": round(float(strength), 6),
        "perturbation_norm": round(float(perturbation_norm), 6),
        "baseline_logit_diff": "" if base_diff is None else round(float(base_diff), 6),
        "logit_diff": "" if curr_diff is None else round(float(curr_diff), 6),
        "delta_logit_diff": delta_diff,
        "baseline_top1_id": int(base_top1),
        "intervened_top1_id": int(curr_top1),
        "top1_changed": bool(base_top1 != curr_top1),
        "kl_div_from_baseline": round(float(kl_div), 6),
    }


def _run_batch_with_hook(
    model: Any,
    tokens: torch.Tensor,
    last_indices: list[int],
    hook_fn: Any,
) -> torch.Tensor:
    """Run forward pass with hook at HOOK_NAME and return last-token logits [B, V]."""
    b_idx = torch.arange(len(last_indices), device=tokens.device, dtype=torch.long)
    idx_t = torch.tensor(last_indices, device=tokens.device, dtype=torch.long)
    with torch.no_grad():
        logits = model.run_with_hooks(tokens, fwd_hooks=[(HOOK_NAME, hook_fn)])
        last_logits = logits[b_idx, idx_t, :].detach().cpu()
    del logits
    return last_logits


def run_interventions(
    model: Any,
    sae: Any,
    frozen_config_path: str | Path,
    all_prompts: list[dict[str, Any]],
    device: str,
    batch_size: int,
    csv_path: str | Path,
    json_path: str | Path,
) -> list[dict[str, Any]]:
    """Execute baseline on dev and full 14-condition interventions on test/unrelated."""
    frozen = verify_frozen_config(frozen_config_path)
    tol = float(frozen["no_change_tolerance"])
    seeds = [int(s) for s in frozen["random_seeds"]]

    rows: list[dict[str, Any]] = []

    for feature_name in FEATURE_NAMES:
        f_cfg = frozen["features"][feature_name]
        latent_id = int(f_cfg["latent_id"])
        s_val = float(f_cfg["steering_s"])
        s2_val = float(f_cfg["steering_2s"])
        d_j = get_sae_decoder_dir(sae, latent_id).to(device)
        d_j_norm = float(torch.linalg.vector_norm(d_j).item())
        d_model = int(d_j.shape[0])
        unit_rand_dirs = {seed: _make_unit_random_dir(d_model, seed).to(device) for seed in seeds}

        feat_prompts = [r for r in all_prompts if r["feature_name"] == feature_name]
        dev_prompts = [r for r in feat_prompts if r["split"] == "dev"]
        eval_prompts = [r for r in feat_prompts if r["split"] in ("test", "unrelated")]

        # 1. Dev / dev_confound: baseline activation & score only (no test leakage)
        for batch in batch_iter(dev_prompts, batch_size):
            tokens, last_indices = tokenize_batch(model, [r["text"] for r in batch], device=device)
            b_idx = torch.arange(len(batch), device=tokens.device, dtype=torch.long)
            idx_t = torch.tensor(last_indices, device=tokens.device, dtype=torch.long)

            with torch.no_grad():
                logits, cache = model.run_with_cache(
                    tokens, names_filter=lambda name: name == HOOK_NAME
                )
                h_last = cache[HOOK_NAME][b_idx, idx_t, :]
                acts = encode_sae(sae, h_last)[:, latent_id].detach().cpu()
                last_logits = logits[b_idx, idx_t, :].detach().cpu()

            for i, rec in enumerate(batch):
                base_diff = _compute_logit_diff(last_logits[i], rec["target_id"], rec["contrast_id"])
                top1 = int(torch.argmax(last_logits[i]).item())
                rows.append(
                    _build_row(
                        rec=rec,
                        latent_id=latent_id,
                        condition="baseline",
                        is_random_control=False,
                        control_seed="",
                        activation=float(acts[i].item()),
                        strength=0.0,
                        perturbation_norm=0.0,
                        base_diff=base_diff,
                        curr_diff=base_diff,
                        base_top1=top1,
                        curr_top1=top1,
                        kl_div=0.0,
                    )
                )
            del logits, cache, h_last, last_logits
        cleanup_memory()

        # 2. Test A, Test B, and Unrelated: full 14-condition causal battery
        for batch in batch_iter(eval_prompts, batch_size):
            tokens, last_indices = tokenize_batch(model, [r["text"] for r in batch], device=device)
            b_idx = torch.arange(len(batch), device=tokens.device, dtype=torch.long)
            idx_t = torch.tensor(last_indices, device=tokens.device, dtype=torch.long)

            with torch.no_grad():
                base_logits_full, cache = model.run_with_cache(
                    tokens, names_filter=lambda name: name == HOOK_NAME
                )
                h_last = cache[HOOK_NAME][b_idx, idx_t, :]
                f_vals = encode_sae(sae, h_last)[:, latent_id].detach()
                base_last_logits = base_logits_full[b_idx, idx_t, :].detach().cpu()
                base_probs = F.softmax(base_last_logits, dim=-1)

            base_diffs = [
                _compute_logit_diff(base_last_logits[i], batch[i]["target_id"], batch[i]["contrast_id"])
                for i in range(len(batch))
            ]
            base_top1s = [int(torch.argmax(base_last_logits[i]).item()) for i in range(len(batch))]
            f_vals_cpu = f_vals.detach().cpu().tolist()

            # Condition: baseline
            for i, rec in enumerate(batch):
                rows.append(
                    _build_row(
                        rec=rec,
                        latent_id=latent_id,
                        condition="baseline",
                        is_random_control=False,
                        control_seed="",
                        activation=f_vals_cpu[i],
                        strength=0.0,
                        perturbation_norm=0.0,
                        base_diff=base_diffs[i],
                        curr_diff=base_diffs[i],
                        base_top1=base_top1s[i],
                        curr_top1=base_top1s[i],
                        kl_div=0.0,
                    )
                )

            # Condition: no_change (strict tolerance assertion)
            def no_change_hook(act: torch.Tensor, hook: Any) -> torch.Tensor:
                return act

            nc_last_logits = _run_batch_with_hook(model, tokens, last_indices, no_change_hook)
            for i, rec in enumerate(batch):
                max_diff = float(torch.max(torch.abs(nc_last_logits[i] - base_last_logits[i])).item())
                assert max_diff < tol, (
                    f"no_change hook exceeded tolerance {tol} on {rec['prompt_id']}: {max_diff}"
                )
                curr_diff = _compute_logit_diff(nc_last_logits[i], rec["target_id"], rec["contrast_id"])
                curr_top1 = int(torch.argmax(nc_last_logits[i]).item())
                log_p = F.log_softmax(nc_last_logits[i], dim=-1)
                kl = max(0.0, float(F.kl_div(log_p, base_probs[i], reduction="sum").item()))
                rows.append(
                    _build_row(
                        rec=rec,
                        latent_id=latent_id,
                        condition="no_change",
                        is_random_control=False,
                        control_seed="",
                        activation=f_vals_cpu[i],
                        strength=0.0,
                        perturbation_norm=0.0,
                        base_diff=base_diffs[i],
                        curr_diff=curr_diff,
                        base_top1=base_top1s[i],
                        curr_top1=curr_top1,
                        kl_div=kl,
                    )
                )
            del nc_last_logits

            # Helper to apply additive vector deltas at HOOK_NAME position last_indices
            def _eval_delta_condition(
                cond_name: str,
                deltas_tensor: torch.Tensor,  # [B, d_model]
                strengths: list[float],
                norms: list[float],
                is_rand: bool,
                seed_val: int | str,
                skip_zero_norm: bool = False,
            ) -> None:
                def delta_hook(act: torch.Tensor, hook: Any) -> torch.Tensor:
                    out = act.clone()
                    out[b_idx, idx_t, :] = out[b_idx, idx_t, :] + deltas_tensor.to(out.device)
                    return out

                curr_last_logits = _run_batch_with_hook(model, tokens, last_indices, delta_hook)
                for i, rec in enumerate(batch):
                    if skip_zero_norm and norms[i] <= 0.0:
                        continue
                    curr_diff = _compute_logit_diff(curr_last_logits[i], rec["target_id"], rec["contrast_id"])
                    curr_top1 = int(torch.argmax(curr_last_logits[i]).item())
                    log_p = F.log_softmax(curr_last_logits[i], dim=-1)
                    kl = max(0.0, float(F.kl_div(log_p, base_probs[i], reduction="sum").item()))
                    rows.append(
                        _build_row(
                            rec=rec,
                            latent_id=latent_id,
                            condition=cond_name,
                            is_random_control=is_rand,
                            control_seed=seed_val,
                            activation=f_vals_cpu[i],
                            strength=strengths[i],
                            perturbation_norm=norms[i],
                            base_diff=base_diffs[i],
                            curr_diff=curr_diff,
                            base_top1=base_top1s[i],
                            curr_top1=curr_top1,
                            kl_div=kl,
                        )
                    )
                del curr_last_logits

            # Condition: ablation (h' = h - f_j(h) d_j)
            abl_deltas = -(f_vals.unsqueeze(-1)) * d_j.unsqueeze(0)
            abl_norms = [float(torch.linalg.vector_norm(abl_deltas[i]).item()) for i in range(len(batch))]
            abl_strengths = [-float(f_vals_cpu[i]) for i in range(len(batch))]
            _eval_delta_condition("ablation", abl_deltas, abl_strengths, abl_norms, False, "")

            if any(n > 0.0 for n in abl_norms):
                abl_norm_t = torch.tensor(abl_norms, device=device, dtype=torch.float32).unsqueeze(-1)
                for seed in seeds:
                    rand_deltas = abl_norm_t * unit_rand_dirs[seed].unsqueeze(0)
                    _eval_delta_condition(
                        f"ablation_rand_seed{seed}",
                        rand_deltas,
                        abl_strengths,
                        abl_norms,
                        True,
                        seed,
                        skip_zero_norm=True,
                    )

            # Conditions: steer_s and steer_2s
            for cond_prefix, s_mag in (("steer_s", s_val), ("steer_2s", s2_val)):
                s_delta_single = s_mag * d_j
                s_deltas = s_delta_single.unsqueeze(0).expand(len(batch), -1)
                s_norm = float(abs(s_mag) * d_j_norm)
                s_norms = [s_norm] * len(batch)
                s_strengths = [s_mag] * len(batch)
                _eval_delta_condition(cond_prefix, s_deltas, s_strengths, s_norms, False, "")

                for seed in seeds:
                    rand_deltas = (s_norm * unit_rand_dirs[seed]).unsqueeze(0).expand(len(batch), -1)
                    _eval_delta_condition(
                        f"{cond_prefix}_rand_seed{seed}",
                        rand_deltas,
                        s_strengths,
                        s_norms,
                        True,
                        seed,
                    )

            del base_logits_full, cache, h_last, f_vals, base_last_logits, base_probs
        cleanup_memory()

    # Auto-export combined CSV & JSON
    csv_out = Path(csv_path)
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    with csv_out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    save_json(json_path, rows)
    return rows
