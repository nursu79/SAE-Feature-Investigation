"""Statistical analysis: baseline summaries, intact-pair bootstrap CIs, KL damage, and counterexamples."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.datasets import FEATURE_NAMES
from src.utils import save_json


BOOTSTRAP_ITERS = 5000
BOOTSTRAP_SEED = 42
MAIN_INTERVENTIONS = ("ablation", "steer_s", "steer_2s")


def _paired_bootstrap_ci(
    values: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = BOOTSTRAP_ITERS,
) -> tuple[float, float, float]:
    """Compute sample mean and 95% percentile bootstrap CI over intact pairs."""
    n = len(values)
    if n == 0:
        return 0.0, 0.0, 0.0
    mean_val = float(np.mean(values))
    if n == 1:
        return round(mean_val, 4), round(mean_val, 4), round(mean_val, 4)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = values[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return round(mean_val, 4), round(float(lo), 4), round(float(hi), 4)


def _paired_bootstrap_bundle(
    real_vals: np.ndarray,
    rand_vals: np.ndarray,
    idx: np.ndarray,
) -> dict[str, float]:
    """Compute real, rand, and (real - rand) stats using identical intact-pair indices."""
    diff_vals = real_vals - rand_vals
    n = len(real_vals)
    if n == 0:
        return {
            "n_pairs": 0,
            "real_mean": 0.0,
            "real_ci95_lo": 0.0,
            "real_ci95_hi": 0.0,
            "rand_mean": 0.0,
            "rand_ci95_lo": 0.0,
            "rand_ci95_hi": 0.0,
            "real_minus_rand_mean": 0.0,
            "real_minus_rand_ci95_lo": 0.0,
            "real_minus_rand_ci95_hi": 0.0,
        }

    def _stats(arr: np.ndarray) -> tuple[float, float, float]:
        m = float(np.mean(arr))
        if n == 1:
            return round(m, 4), round(m, 4), round(m, 4)
        bm = arr[idx].mean(axis=1)
        lo, hi = np.percentile(bm, [2.5, 97.5])
        return round(m, 4), round(float(lo), 4), round(float(hi), 4)

    rm, rlo, rhi = _stats(real_vals)
    cm, clo, chi = _stats(rand_vals)
    dm, dlo, dhi = _stats(diff_vals)
    return {
        "n_pairs": int(n),
        "real_mean": rm,
        "real_ci95_lo": rlo,
        "real_ci95_hi": rhi,
        "rand_mean": cm,
        "rand_ci95_lo": clo,
        "rand_ci95_hi": chi,
        "real_minus_rand_mean": dm,
        "real_minus_rand_ci95_lo": dlo,
        "real_minus_rand_ci95_hi": dhi,
    }


def analyze_results(
    csv_path: str | Path,
    prompts_json: list[dict[str, Any]],
    output_path: str | Path,
) -> dict[str, Any]:
    """Compute all statistical summaries and export summary_stats.json."""
    df = pd.read_csv(csv_path)
    prompt_lookup = {p["prompt_id"]: p for p in prompts_json}
    rng = np.random.default_rng(BOOTSTRAP_SEED)

    summary: dict[str, Any] = {
        "bootstrap_iterations": BOOTSTRAP_ITERS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "features": {},
    }

    for feat in FEATURE_NAMES:
        fdf = df[df["feature_name"] == feat].copy()
        latent_id = int(fdf["latent_id"].iloc[0])

        # 1. Baseline preferences by (split, family, label)
        base_rows = fdf[(fdf["condition"] == "baseline") & (fdf["split"] != "unrelated")].copy()
        base_rows["baseline_logit_diff"] = pd.to_numeric(base_rows["baseline_logit_diff"])
        baseline_prefs: list[dict[str, Any]] = []
        for (split, family, label), grp in base_rows.groupby(["split", "family", "label"], sort=True):
            vals = grp["baseline_logit_diff"].to_numpy(dtype=np.float64)
            correct_sign = (vals > 0) if label == "positive" else (vals < 0)
            baseline_prefs.append(
                {
                    "split": str(split),
                    "family": str(family),
                    "label": str(label),
                    "n": int(len(vals)),
                    "mean_logit_diff": round(float(np.mean(vals)), 4),
                    "std_logit_diff": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
                    "pct_positive_logit_diff": round(float(np.mean(vals > 0) * 100.0), 2),
                    "pct_expected_sign": round(float(np.mean(correct_sign) * 100.0), 2),
                }
            )

        # 2. Activation summaries across all families (using baseline condition)
        all_base = fdf[fdf["condition"] == "baseline"].copy()
        all_base["confound_type"] = all_base["prompt_id"].map(
            lambda pid: prompt_lookup.get(pid, {}).get("confound_type", "")
        )
        act_summaries: list[dict[str, Any]] = []
        for (split, family, label, ctype), grp in all_base.groupby(
            ["split", "family", "label", "confound_type"], sort=True
        ):
            acts = grp["activation"].to_numpy(dtype=np.float64)
            act_summaries.append(
                {
                    "split": str(split),
                    "family": str(family),
                    "label": str(label),
                    "confound_type": str(ctype),
                    "n": int(len(acts)),
                    "mean": round(float(np.mean(acts)), 4),
                    "median": round(float(np.median(acts)), 4),
                    "std": round(float(np.std(acts, ddof=1)) if len(acts) > 1 else 0.0, 4),
                    "frac_active": round(float(np.mean(acts > 0)), 4),
                }
            )

        # 3. Held-out test intervention effects with intact-pair bootstrap
        test_df = fdf[fdf["split"] == "test"].copy()
        test_df["delta_logit_diff"] = pd.to_numeric(test_df["delta_logit_diff"])

        # Precompute matched random mean per (prompt_id, base_cond)
        rand_means: dict[tuple[str, str], float] = {}
        for cond in MAIN_INTERVENTIONS:
            rsub = test_df[test_df["condition"].str.startswith(f"{cond}_rand_seed")]
            grouped_r = rsub.groupby("prompt_id")["delta_logit_diff"].mean()
            for pid, val in grouped_r.items():
                rand_means[(str(pid), cond)] = float(val)

        def _compute_scope_effects(scope_df: pd.DataFrame) -> dict[str, Any]:
            pair_ids = sorted(scope_df["pair_id"].unique().tolist())
            n_pairs = len(pair_ids)
            boot_idx = rng.integers(0, n_pairs, size=(BOOTSTRAP_ITERS, n_pairs)) if n_pairs > 1 else np.zeros((1, 1), dtype=int)

            out_scope: dict[str, Any] = {}
            for cond in MAIN_INTERVENTIONS:
                out_scope[cond] = {}
                csub = scope_df[scope_df["condition"] == cond]
                for lbl in ("positive", "negative"):
                    lsub = csub[csub["label"] == lbl].set_index("pair_id")
                    real_arr = np.array([float(lsub.loc[pid, "delta_logit_diff"]) for pid in pair_ids], dtype=np.float64)
                    rand_arr = np.array(
                        [
                            rand_means.get((str(lsub.loc[pid, "prompt_id"]), cond), 0.0)
                            for pid in pair_ids
                        ],
                        dtype=np.float64,
                    )
                    out_scope[cond][lbl] = _paired_bootstrap_bundle(real_arr, rand_arr, boot_idx)
            return out_scope

        intervention_effects: dict[str, Any] = {
            "overall_test": _compute_scope_effects(test_df),
            "by_family": {},
        }
        for fam in sorted(test_df["family"].unique().tolist()):
            intervention_effects["by_family"][fam] = _compute_scope_effects(
                test_df[test_df["family"] == fam]
            )

        # 4. Unrelated prompts collateral damage (KL & top-1 flip rate)
        unrel_df = fdf[fdf["split"] == "unrelated"].copy()
        unrelated_stats: dict[str, Any] = {}
        for cond in ("no_change", "ablation", "steer_s", "steer_2s"):
            csub = unrel_df[unrel_df["condition"] == cond]
            kls = csub["kl_div_from_baseline"].to_numpy(dtype=np.float64)
            flips = csub["top1_changed"].astype(bool).to_numpy()
            entry: dict[str, Any] = {
                "n": int(len(csub)),
                "top1_flip_count": int(np.sum(flips)),
                "top1_flip_rate": round(float(np.mean(flips)) if len(flips) else 0.0, 4),
                "kl_mean": round(float(np.mean(kls)) if len(kls) else 0.0, 6),
                "kl_median": round(float(np.median(kls)) if len(kls) else 0.0, 6),
                "kl_max": round(float(np.max(kls)) if len(kls) else 0.0, 6),
            }
            if cond in MAIN_INTERVENTIONS:
                rsub = unrel_df[unrel_df["condition"].str.startswith(f"{cond}_rand_seed")]
                all_pids = csub["prompt_id"].tolist()
                if len(rsub) > 0 and len(all_pids) > 0:
                    per_pid_kl = rsub.groupby("prompt_id")["kl_div_from_baseline"].mean().to_dict()
                    per_pid_flip = (
                        rsub.groupby("prompt_id")["top1_changed"]
                        .apply(lambda s: s.astype(bool).mean())
                        .to_dict()
                    )
                    full_rkls = np.array([per_pid_kl.get(pid, 0.0) for pid in all_pids], dtype=np.float64)
                    full_rflips = np.array([per_pid_flip.get(pid, 0.0) for pid in all_pids], dtype=np.float64)
                    active_pids = set(per_pid_kl.keys())
                    active_real = csub[csub["prompt_id"].isin(active_pids)]["kl_div_from_baseline"].to_numpy(dtype=np.float64)
                    active_rand = np.array([per_pid_kl[pid] for pid in all_pids if pid in active_pids], dtype=np.float64)

                    entry["rand_n_runs"] = int(len(rsub))
                    entry["rand_n_nonzero_prompts"] = int(len(per_pid_kl))
                    entry["rand_top1_flip_rate"] = round(float(np.mean(full_rflips)), 4)
                    entry["rand_kl_mean"] = round(float(np.mean(full_rkls)), 6)
                    entry["rand_kl_median"] = round(float(np.median(full_rkls)), 6)
                    entry["rand_kl_max"] = round(float(np.max(full_rkls)), 6)
                    entry["real_active_kl_mean"] = round(float(np.mean(active_real)) if len(active_real) else 0.0, 6)
                    entry["rand_active_kl_mean"] = round(float(np.mean(active_rand)) if len(active_rand) else 0.0, 6)
                else:
                    entry["rand_n_runs"] = 0
                    entry["rand_n_nonzero_prompts"] = 0
                    entry["rand_top1_flip_rate"] = 0.0
                    entry["rand_kl_mean"] = 0.0
                    entry["rand_kl_median"] = 0.0
                    entry["rand_kl_max"] = 0.0
                    entry["real_active_kl_mean"] = 0.0
                    entry["rand_active_kl_mean"] = 0.0
            unrelated_stats[cond] = entry

        # 5. Inactive cases, baseline failures, and counterexamples (zero filtering)
        test_base = all_base[all_base["split"] == "test"].copy()
        test_base["baseline_logit_diff"] = pd.to_numeric(test_base["baseline_logit_diff"])

        inactive_pos = test_base[(test_base["label"] == "positive") & (test_base["activation"] == 0.0)]
        active_neg_or_unrel = all_base[
            (all_base["split"].isin(["test", "unrelated"]))
            & (all_base["label"].isin(["negative", "unrelated"]))
            & (all_base["activation"] > 0.0)
        ].sort_values("activation", ascending=False)

        base_failures = test_base[
            ((test_base["label"] == "positive") & (test_base["baseline_logit_diff"] <= 0.0))
            | ((test_base["label"] == "negative") & (test_base["baseline_logit_diff"] >= 0.0))
        ]

        # Notable counterexamples: positive prompts where ablation increased logit_diff (or stayed near 0 despite act > 0)
        abl_pos = test_df[(test_df["condition"] == "ablation") & (test_df["label"] == "positive")].copy()
        abl_pos = abl_pos.sort_values("delta_logit_diff", ascending=False)
        steer_neg = test_df[(test_df["condition"] == "steer_2s") & (test_df["label"] == "negative")].copy()
        steer_neg = steer_neg.sort_values("delta_logit_diff", ascending=True)

        def _brief_rows(sub: pd.DataFrame, col: str, limit: int = 5) -> list[dict[str, Any]]:
            items: list[dict[str, Any]] = []
            for _, row in sub.head(limit).iterrows():
                pid = str(row["prompt_id"])
                items.append(
                    {
                        "prompt_id": pid,
                        "family": str(row["family"]),
                        "label": str(row["label"]),
                        "text": prompt_lookup.get(pid, {}).get("text", ""),
                        "activation": round(float(row["activation"]), 4),
                        "baseline_logit_diff": None
                        if pd.isna(row["baseline_logit_diff"]) or row["baseline_logit_diff"] == ""
                        else round(float(row["baseline_logit_diff"]), 4),
                        col: None if pd.isna(row[col]) or row[col] == "" else round(float(row[col]), 4),
                    }
                )
            return items

        summary["features"][feat] = {
            "latent_id": latent_id,
            "baseline_preferences": baseline_prefs,
            "activation_summaries": act_summaries,
            "intervention_effects": intervention_effects,
            "unrelated_collateral_damage": unrelated_stats,
            "inactive_and_counterexamples": {
                "inactive_positive_test_count": int(len(inactive_pos)),
                "inactive_positive_test_total": int(len(test_base[test_base["label"] == "positive"])),
                "inactive_positive_examples": _brief_rows(inactive_pos, "activation"),
                "unexpected_active_neg_or_unrelated": _brief_rows(active_neg_or_unrel, "activation"),
                "baseline_failure_count": int(len(base_failures)),
                "baseline_failure_examples": _brief_rows(base_failures, "baseline_logit_diff"),
                "ablation_positive_counterexamples": _brief_rows(abl_pos, "delta_logit_diff", limit=3),
                "steer2s_negative_weakest_or_reversed": _brief_rows(steer_neg, "delta_logit_diff", limit=3),
            },
        }

    save_json(output_path, summary)
    return summary
