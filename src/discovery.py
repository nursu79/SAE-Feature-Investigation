"""Dev-only candidate SAE latent discovery, confound checks, and steering sweep."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from src.datasets import FEATURE_NAMES
from src.utils import (
    HOOK_NAME,
    batch_iter,
    cleanup_memory,
    encode_sae,
    get_sae_decoder_dir,
    save_json,
    tokenize_batch,
)


STEER_MULTIPLIERS = (0.5, 1.0, 1.5, 2.0, 3.0)
MIN_DEV_STEER_DELTA = 0.5
MAX_DEV_STEER_KL = 0.5


def _collect_dev_activations_and_scores(
    model: Any,
    sae: Any,
    dev_records: list[dict[str, Any]],
    device: str,
    batch_size: int,
) -> tuple[torch.Tensor, np.ndarray]:
    """Return (acts[N, d_sae] on CPU, baseline_logit_diff[N])."""
    all_acts: list[torch.Tensor] = []
    all_scores: list[float] = []

    for batch in batch_iter(dev_records, batch_size):
        texts = [r["text"] for r in batch]
        tokens, last_indices = tokenize_batch(model, texts, device=device)

        with torch.no_grad():
            logits, cache = model.run_with_cache(
                tokens,
                names_filter=lambda name: name == HOOK_NAME,
            )
            resid = cache[HOOK_NAME]
            idx_t = torch.tensor(last_indices, device=resid.device, dtype=torch.long)
            b_idx = torch.arange(len(batch), device=resid.device, dtype=torch.long)
            h_last = resid[b_idx, idx_t, :]
            acts = encode_sae(sae, h_last).detach().cpu()

            last_logits = logits[b_idx, idx_t, :]
            for i, rec in enumerate(batch):
                t_id = int(rec["target_id"])
                c_id = int(rec["contrast_id"])
                score = float((last_logits[i, t_id] - last_logits[i, c_id]).item())
                all_scores.append(score)

        all_acts.append(acts)
        del cache, logits, resid, h_last, last_logits

    cleanup_memory()
    return torch.cat(all_acts, dim=0), np.array(all_scores, dtype=np.float64)


def _sweep_steering_strength_on_dev(
    model: Any,
    sae: Any,
    dev_main_records: list[dict[str, Any]],
    latent_id: int,
    mu_pos_active: float,
    device: str,
    batch_size: int,
) -> tuple[float, list[dict[str, Any]]]:
    """Sweep candidate steering strengths s on Dev prompts (KL-bounded)."""
    d_j = get_sae_decoder_dir(sae, latent_id).to(device)
    neg_records = [r for r in dev_main_records if r["label"] == "negative"]

    # Cache baseline logits and probs on dev_main_neg for exact KL and delta calculation
    base_probs_list: list[torch.Tensor] = []
    base_scores: list[float] = []
    for batch in batch_iter(neg_records, batch_size):
        tokens, last_indices = tokenize_batch(model, [r["text"] for r in batch], device=device)
        with torch.no_grad():
            logits = model(tokens)
            b_idx = torch.arange(len(batch), device=logits.device, dtype=torch.long)
            idx_t = torch.tensor(last_indices, device=logits.device, dtype=torch.long)
            last_logits = logits[b_idx, idx_t, :]
            probs = F.softmax(last_logits, dim=-1).detach().cpu()
            for i, rec in enumerate(batch):
                base_probs_list.append(probs[i])
                base_scores.append(
                    float((last_logits[i, rec["target_id"]] - last_logits[i, rec["contrast_id"]]).item())
                )
        del logits, last_logits
    cleanup_memory()

    sweep_log: list[dict[str, Any]] = []
    for mult in STEER_MULTIPLIERS:
        cand_s = float(mult * mu_pos_active)
        deltas: list[float] = []
        kls: list[float] = []
        offset = 0

        for batch in batch_iter(neg_records, batch_size):
            tokens, last_indices = tokenize_batch(model, [r["text"] for r in batch], device=device)
            b_idx = torch.arange(len(batch), device=tokens.device, dtype=torch.long)
            idx_t = torch.tensor(last_indices, device=tokens.device, dtype=torch.long)

            def steer_hook(act: torch.Tensor, hook: Any) -> torch.Tensor:
                out = act.clone()
                out[b_idx, idx_t, :] = out[b_idx, idx_t, :] + cand_s * d_j
                return out

            with torch.no_grad():
                logits = model.run_with_hooks(
                    tokens,
                    fwd_hooks=[(HOOK_NAME, steer_hook)],
                )
                last_logits = logits[b_idx, idx_t, :]
                log_probs = F.log_softmax(last_logits, dim=-1).detach().cpu()
                for i, rec in enumerate(batch):
                    score = float(
                        (last_logits[i, rec["target_id"]] - last_logits[i, rec["contrast_id"]]).item()
                    )
                    deltas.append(score - base_scores[offset + i])
                    kl = float(
                        F.kl_div(
                            log_probs[i],
                            base_probs_list[offset + i],
                            reduction="sum",
                            log_target=False,
                        ).item()
                    )
                    kls.append(max(0.0, kl))
            offset += len(batch)
            del logits, last_logits
        cleanup_memory()

        sweep_log.append(
            {
                "multiplier": mult,
                "candidate_s": round(cand_s, 4),
                "dev_neg_mean_delta_score": round(float(np.mean(deltas)), 4),
                "dev_neg_mean_kl": round(float(np.mean(kls)), 4),
            }
        )

    # Pick smallest s meeting delta >= 0.5 and KL <= 0.5; otherwise best delta within KL <= 0.5
    eligible = [
        row
        for row in sweep_log
        if row["dev_neg_mean_delta_score"] >= MIN_DEV_STEER_DELTA
        and row["dev_neg_mean_kl"] <= MAX_DEV_STEER_KL
    ]
    if eligible:
        chosen = eligible[0]
    else:
        kl_ok = [row for row in sweep_log if row["dev_neg_mean_kl"] <= MAX_DEV_STEER_KL]
        pool = kl_ok if kl_ok else sweep_log
        chosen = max(pool, key=lambda r: (r["dev_neg_mean_delta_score"], -r["dev_neg_mean_kl"]))

    return float(chosen["candidate_s"]), sweep_log


def _hypotheses_for_feature(feature_name: str, latent_id: int) -> dict[str, str]:
    if feature_name == "negation_polarity":
        return {
            "hypothesis_A_semantic": (
                f"Latent {latent_id} encodes generalized claim negation / polarity inversion "
                "propagated to the answer position, independent of the literal word 'not'."
            ),
            "hypothesis_B_lexical": (
                f"Latent {latent_id} acts primarily as a surface lexical detector for explicit "
                "'not'/'n't' constructions rather than abstract negation meaning."
            ),
            "test_family_B_prediction": (
                "If Hypothesis A holds, Latent {id} should remain active and causally shift logits "
                "on Test Family B ('never', 'no longer', 'failed to', 'without', 'refused to'), "
                "which contains zero 'not'/'n't' tokens. If Hypothesis B holds, Test Family B "
                "activations and ablation effects will drop sharply toward zero."
            ).format(id=latent_id),
        }
    return {
        "hypothesis_A_semantic": (
            f"Latent {latent_id} encodes past-vs-present temporal framing at the subject noun "
            "immediately preceding 'was'/'is', generalizing across diverse time expressions."
        ),
        "hypothesis_B_lexical": (
            f"Latent {latent_id} acts primarily as a detector for explicit Dev temporal phrases "
            "('Last year', 'Yesterday', 'Earlier', 'Back then') rather than general past framing."
        ),
        "test_family_B_prediction": (
            "If Hypothesis A holds, Latent {id} should generalize to Test Family B (historical "
            "dates/eras + irregular past verbs with zero Dev cues). If Hypothesis B holds, "
            "Test Family B activations and causal effects will collapse relative to Test Family A."
        ).format(id=latent_id),
    }


def run_discovery(
    model: Any,
    sae: Any,
    all_prompts: list[dict[str, Any]],
    device: str,
    batch_size: int,
    output_path: str | None = None,
) -> dict[str, Any]:
    """Execute Dev-only latent search and steering strength selection."""
    # HARD FIREWALL: keep only split == "dev"
    dev_only = [dict(r) for r in all_prompts if r["split"] == "dev"]
    assert all(r["split"] == "dev" for r in dev_only)

    results: dict[str, Any] = {"features": {}}
    chosen_latents: set[int] = set()

    for feature_name in FEATURE_NAMES:
        feat_dev = [r for r in dev_only if r["feature_name"] == feature_name]
        acts, base_scores = _collect_dev_activations_and_scores(
            model, sae, feat_dev, device=device, batch_size=batch_size
        )

        idx_pos = [i for i, r in enumerate(feat_dev) if r["family"] != "dev_confound" and r["label"] == "positive"]
        idx_neg = [i for i, r in enumerate(feat_dev) if r["family"] != "dev_confound" and r["label"] == "negative"]
        idx_sem = [i for i, r in enumerate(feat_dev) if r["confound_type"] == "semantic_no_cue"]
        idx_cue = [i for i, r in enumerate(feat_dev) if r["confound_type"] == "cue_without_meaning"]

        # Dev baseline sanity check
        pos_scores = base_scores[idx_pos]
        neg_scores = base_scores[idx_neg]
        pair_correct = float(np.mean(pos_scores > neg_scores))
        dev_baseline_summary = {
            "dev_pos_mean_logit_diff": round(float(np.mean(pos_scores)), 4),
            "dev_neg_mean_logit_diff": round(float(np.mean(neg_scores)), 4),
            "dev_pair_separation_accuracy": round(pair_correct, 4),
        }

        acts_pos = acts[idx_pos]
        acts_neg = acts[idx_neg]
        acts_sem = acts[idx_sem]
        acts_cue = acts[idx_cue]

        mu_pos = acts_pos.mean(dim=0)
        mu_neg = acts_neg.mean(dim=0)
        raw_gap = mu_pos - mu_neg
        pos_freq = (acts_pos > 0).float().mean(dim=0)
        neg_freq = (acts_neg > 0).float().mean(dim=0)
        mu_sem = acts_sem.mean(dim=0)
        mu_cue = acts_cue.mean(dim=0)
        conf_sel = mu_sem - mu_cue
        # Bound confound adjustment by raw_gap so zero-separation template latents cannot dominate.
        bounded_conf = torch.clamp(conf_sel, min=-raw_gap, max=raw_gap)
        composite = raw_gap * pos_freq + 0.25 * bounded_conf

        # Eligibility mask: active on >= 50% of dev positive prompts and positive gap
        eligible_mask = (pos_freq >= 0.5) & (raw_gap > 0)
        if not bool(eligible_mask.any()):
            eligible_mask = (pos_freq > 0) & (raw_gap > 0)
        if not bool(eligible_mask.any()):
            eligible_mask = torch.ones_like(raw_gap, dtype=torch.bool)

        eligible_ids = torch.where(eligible_mask)[0].tolist()
        ranked_composite = sorted(eligible_ids, key=lambda j: float(composite[j].item()), reverse=True)
        ranked_raw_gap = sorted(eligible_ids, key=lambda j: float(raw_gap[j].item()), reverse=True)

        # Select top distinct latent not already claimed by an earlier feature
        selected_id = next(j for j in ranked_composite if j not in chosen_latents)
        chosen_latents.add(selected_id)

        def _row(j: int) -> dict[str, Any]:
            return {
                "latent_id": int(j),
                "mu_pos": round(float(mu_pos[j].item()), 4),
                "mu_neg": round(float(mu_neg[j].item()), 4),
                "raw_gap": round(float(raw_gap[j].item()), 4),
                "pos_active_freq": round(float(pos_freq[j].item()), 4),
                "neg_active_freq": round(float(neg_freq[j].item()), 4),
                "mu_confound_semantic_no_cue": round(float(mu_sem[j].item()), 4),
                "mu_confound_cue_without_meaning": round(float(mu_cue[j].item()), 4),
                "confound_selectivity": round(float(conf_sel[j].item()), 4),
                "composite_score": round(float(composite[j].item()), 4),
            }

        # 3 strongly active & 3 weak/zero Dev examples for the chosen latent
        lat_acts = acts[:, selected_id].tolist()
        dev_with_act = [
            {
                "prompt_id": feat_dev[i]["prompt_id"],
                "family": feat_dev[i]["family"],
                "label": feat_dev[i]["label"],
                "confound_type": feat_dev[i]["confound_type"],
                "text": feat_dev[i]["text"],
                "activation": round(float(lat_acts[i]), 4),
                "baseline_logit_diff": round(float(base_scores[i]), 4),
            }
            for i in range(len(feat_dev))
        ]
        strong_examples = sorted(dev_with_act, key=lambda x: x["activation"], reverse=True)[:3]
        weak_examples = sorted(dev_with_act, key=lambda x: x["activation"])[:3]
        pos_dev = [x for x in dev_with_act if x["label"] == "positive"]
        weakest_pos_examples = sorted(pos_dev, key=lambda x: x["activation"])[:3]
        zero_pos_dev_count = sum(1 for x in pos_dev if x["activation"] == 0.0)

        pos_vals = acts_pos[:, selected_id]
        nonzero_pos = pos_vals[pos_vals > 0]
        mu_pos_active = float(nonzero_pos.mean().item()) if nonzero_pos.numel() > 0 else 1.0

        dev_main = [r for r in feat_dev if r["family"] != "dev_confound"]
        steering_s, sweep_log = _sweep_steering_strength_on_dev(
            model,
            sae,
            dev_main,
            latent_id=selected_id,
            mu_pos_active=mu_pos_active,
            device=device,
            batch_size=batch_size,
        )

        results["features"][feature_name] = {
            "selected_latent_id": int(selected_id),
            "position_rule": "last_token",
            "mu_pos_active": round(mu_pos_active, 4),
            "steering_s": round(steering_s, 4),
            "steering_2s": round(2.0 * steering_s, 4),
            "dev_baseline_summary": dev_baseline_summary,
            "selected_latent_stats": _row(selected_id),
            "hypotheses": _hypotheses_for_feature(feature_name, selected_id),
            "strong_active_dev_examples": strong_examples,
            "weak_or_zero_dev_examples": weak_examples,
            "weakest_positive_dev_examples": weakest_pos_examples,
            "zero_activation_positive_dev_count": int(zero_pos_dev_count),
            "steering_sweep_dev": sweep_log,
            "top_15_by_composite": [_row(j) for j in ranked_composite[:15]],
            "top_15_by_raw_gap": [_row(j) for j in ranked_raw_gap[:15]],
        }

    assert len(chosen_latents) == len(FEATURE_NAMES), "Selected latents must be distinct!"
    if output_path is not None:
        save_json(output_path, results)
    return results
