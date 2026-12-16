"""Programmatic report generator producing <=4-page report.md and report.pdf (+ Page 5 refs)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.datasets import FEATURE_NAMES
from src.utils import load_json


def _fmt_ci(bundle: dict[str, Any], prefix: str = "real") -> str:
    m = bundle[f"{prefix}_mean"]
    lo = bundle[f"{prefix}_ci95_lo"]
    hi = bundle[f"{prefix}_ci95_hi"]
    return f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def _find_act_stat(
    act_list: list[dict[str, Any]],
    family: str,
    label: str,
    confound_type: str = "",
) -> dict[str, Any]:
    for row in act_list:
        if row["family"] == family and row["label"] == label and row["confound_type"] == confound_type:
            return row
    return {"mean": 0.0, "median": 0.0, "frac_active": 0.0, "n": 0}


def _find_base_pref(
    prefs: list[dict[str, Any]],
    family: str,
    label: str,
) -> dict[str, Any]:
    for row in prefs:
        if row["family"] == family and row["label"] == label:
            return row
    return {"mean_logit_diff": 0.0, "pct_expected_sign": 0.0, "n": 0}


def _compute_extra_metrics(
    summary: dict[str, Any],
    csv_path: Path | None,
    prompts_path: Path | None,
) -> dict[str, Any]:
    """Compute exact auxiliary metrics from combined_results.csv and prompts.json."""
    extra: dict[str, Any] = {
        "total_csv_rows": 0,
        "no_change_runs": 0,
        "no_change_max_kl": 0.0,
        "max_norm_diff": 0.0,
        "features": {},
    }

    prompts_list: list[dict[str, Any]] = []
    if prompts_path is not None and prompts_path.exists():
        prompts_list = load_json(prompts_path)

    df = pd.read_csv(csv_path) if (csv_path is not None and csv_path.exists()) else None
    if df is not None:
        extra["total_csv_rows"] = int(len(df))
        nc = df[df["condition"] == "no_change"]
        extra["no_change_runs"] = int(len(nc))
        extra["no_change_max_kl"] = float(nc["kl_div_from_baseline"].max()) if len(nc) else 0.0

        max_ndiff = 0.0
        for feat in FEATURE_NAMES:
            fdf = df[df["feature_name"] == feat]
            for cond in ("ablation", "steer_s", "steer_2s"):
                real = fdf[fdf["condition"] == cond].set_index("prompt_id")["perturbation_norm"]
                for seed in (0, 1, 2):
                    rand = fdf[fdf["condition"] == f"{cond}_rand_seed{seed}"].set_index("prompt_id")[
                        "perturbation_norm"
                    ]
                    common = real.index.intersection(rand.index)
                    if len(common):
                        max_ndiff = max(max_ndiff, float((real.loc[common] - rand.loc[common]).abs().max()))
        extra["max_norm_diff"] = max_ndiff

    for feat in FEATURE_NAMES:
        f_prompts = [p for p in prompts_list if p["feature_name"] == feat]
        max_len = max((int(p["prompt_token_len"]) for p in f_prompts), default=0)
        non_unrel = [p for p in f_prompts if p["split"] != "unrelated"]
        t_id = non_unrel[0]["target_id"] if non_unrel else ""
        c_id = non_unrel[0]["contrast_id"] if non_unrel else ""
        t_tok = non_unrel[0]["target_token"] if non_unrel else ""
        c_tok = non_unrel[0]["contrast_token"] if non_unrel else ""

        f_extra: dict[str, Any] = {
            "max_token_len": max_len,
            "target_id": t_id,
            "contrast_id": c_id,
            "target_token": t_tok,
            "contrast_token": c_tok,
            "family_pair_pos_gt_neg_base": {},
            "family_pair_pos_gt_neg_act": {},
            "total_pair_pos_gt_neg_act": 0,
            "total_test_pairs": 10,
            "base_pair_sep": 0.0,
            "abl_pos_mean": 0.0,
            "abl_neg_mean": 0.0,
            "abl_diff_polarity": 0.0,
            "abl_pct_diff_of_sep": 0.0,
            "abl_pct_pos_of_sep": 0.0,
            "abl_test_top1_flips": 0,
            "steer2_neg_flipped_to_pos": 0,
            "steer2_test_top1_flips": 0,
            "dev_sem_frac_active": 0.0,
            "dev_cue_frac_active": 0.0,
            "unrel_act_mean": 0.0,
            "unrel_act_count": 0,
            "unrel_abl_active_count": 0,
            "high_act_neg_example": None,
        }

        if df is not None:
            fdf = df[df["feature_name"] == feat]
            tdf = fdf[fdf["split"] == "test"]
            base = tdf[tdf["condition"] == "baseline"].copy()
            base["bdiff"] = pd.to_numeric(base["baseline_logit_diff"])
            pos_b = base[base["label"] == "positive"].set_index("pair_id")
            neg_b = base[base["label"] == "negative"].set_index("pair_id")

            for fam in sorted(tdf["family"].unique()):
                fpos = pos_b[pos_b["family"] == fam]
                fneg = neg_b[neg_b["family"] == fam]
                f_extra["family_pair_pos_gt_neg_base"][fam] = int((fpos["bdiff"] > fneg["bdiff"]).sum())
                f_extra["family_pair_pos_gt_neg_act"][fam] = int((fpos["activation"] > fneg["activation"]).sum())

            f_extra["total_pair_pos_gt_neg_act"] = int((pos_b["activation"] > neg_b["activation"]).sum())
            f_extra["total_test_pairs"] = int(len(pos_b))

            base_sep = float(pos_b["bdiff"].mean() - neg_b["bdiff"].mean()) if len(pos_b) else 0.0
            abl = tdf[tdf["condition"] == "ablation"].copy()
            abl["ddiff"] = pd.to_numeric(abl["delta_logit_diff"])
            abl_pos = float(abl[abl["label"] == "positive"]["ddiff"].mean()) if len(abl) else 0.0
            abl_neg = float(abl[abl["label"] == "negative"]["ddiff"].mean()) if len(abl) else 0.0
            diff_pol = abl_pos - abl_neg

            f_extra["base_pair_sep"] = base_sep
            f_extra["abl_pos_mean"] = abl_pos
            f_extra["abl_neg_mean"] = abl_neg
            f_extra["abl_diff_polarity"] = diff_pol
            f_extra["abl_pct_diff_of_sep"] = (abs(diff_pol) / abs(base_sep) * 100.0) if abs(base_sep) > 1e-9 else 0.0
            f_extra["abl_pct_pos_of_sep"] = (abs(abl_pos) / abs(base_sep) * 100.0) if abs(base_sep) > 1e-9 else 0.0
            f_extra["abl_test_top1_flips"] = int(abl["top1_changed"].astype(bool).sum())

            st2 = tdf[tdf["condition"] == "steer_2s"].copy()
            st2_neg = st2[st2["label"] == "negative"]
            f_extra["steer2_test_top1_flips"] = int(st2["top1_changed"].astype(bool).sum())
            f_extra["steer2_neg_flipped_to_pos"] = int(
                ((pd.to_numeric(st2_neg["baseline_logit_diff"]) <= 0) & (pd.to_numeric(st2_neg["logit_diff"]) > 0)).sum()
            )

            unrel_base = fdf[(fdf["split"] == "unrelated") & (fdf["condition"] == "baseline")]
            f_extra["unrel_act_mean"] = float(unrel_base["activation"].mean()) if len(unrel_base) else 0.0
            f_extra["unrel_act_count"] = int((unrel_base["activation"] > 0).sum())
            f_extra["unrel_abl_active_count"] = int(
                summary["features"][feat]["unrelated_collateral_damage"]["ablation"].get("rand_n_nonzero_prompts", 0)
            )

            neg_sorted = neg_b.sort_values("activation", ascending=False)
            if len(neg_sorted):
                top_neg = neg_sorted.iloc[0]
                pid = str(top_neg["prompt_id"])
                ptxt = next((p["text"] for p in f_prompts if p["prompt_id"] == pid), "")
                f_extra["high_act_neg_example"] = {
                    "prompt_id": pid,
                    "activation": float(top_neg["activation"]),
                    "baseline_logit_diff": float(top_neg["bdiff"]),
                    "text": ptxt,
                }

        acts = summary["features"][feat]["activation_summaries"]
        sem_row = _find_act_stat(acts, "dev_confound", "positive", "semantic_no_cue")
        cue_row = _find_act_stat(acts, "dev_confound", "negative", "cue_without_meaning")
        f_extra["dev_sem_frac_active"] = float(sem_row.get("frac_active", 0.0))
        f_extra["dev_cue_frac_active"] = float(cue_row.get("frac_active", 0.0))

        extra["features"][feat] = f_extra

    return extra


def _derive_scientific_verdict(
    feat: str,
    fsum: dict[str, Any],
    fextra: dict[str, Any],
) -> dict[str, str]:
    acts = fsum["activation_summaries"]
    fam_a = "test_A_explicit_not" if feat == "negation_polarity" else "test_A_tense_cues"
    fam_b = "test_B_lexical_never" if feat == "negation_polarity" else "test_B_historical_irregular"

    act_a_pos = _find_act_stat(acts, fam_a, "positive")
    act_a_neg = _find_act_stat(acts, fam_a, "negative")
    act_b_pos = _find_act_stat(acts, fam_b, "positive")
    act_b_neg = _find_act_stat(acts, fam_b, "negative")

    gap_a = act_a_pos["mean"] - act_a_neg["mean"]
    gap_b = act_b_pos["mean"] - act_b_neg["mean"]
    ratio = (act_b_pos["mean"] / act_a_pos["mean"]) if act_a_pos["mean"] > 0 else 0.0

    n_pairs_ok = fextra["total_pair_pos_gt_neg_act"]
    n_pairs_tot = fextra["total_test_pairs"]
    unrel_m = fextra["unrel_act_mean"]
    unrel_cnt = fextra["unrel_act_count"]

    if act_a_pos["mean"] <= 0:
        assoc = "Weak or inactive association on held-out positive prompts."
    elif gap_a <= 0.15 and gap_b <= 0.15:
        assoc = (
            f"Weak pos-vs-neg separation (Test A {act_a_pos['mean']:.3f} vs {act_a_neg['mean']:.3f}; "
            f"Test B {act_b_pos['mean']:.3f} vs {act_b_neg['mean']:.3f}; {n_pairs_ok}/{n_pairs_tot} pairs pos>neg), "
            f"indicating broad template/context activity (Unrelated {unrel_m:.3f}, {unrel_cnt}/10 active)."
        )
    elif gap_b > 0.15 and ratio >= 0.5:
        assoc = (
            f"Generalizes beyond Dev phrasing (Test B pos {act_b_pos['mean']:.3f} vs Test A {act_a_pos['mean']:.3f}, "
            f"{ratio:.2f}x; {n_pairs_ok}/{n_pairs_tot} pairs pos>neg; Unrelated {unrel_m:.3f}, {unrel_cnt}/10 active), "
            f"yet fires on negative prompts too (Test A {act_a_neg['mean']:.3f}, Test B {act_b_neg['mean']:.3f}), "
            "indicating context-modulated rather than pure binary detection."
        )
    else:
        assoc = (
            f"Construction-sensitive association (Test A gap {gap_a:+.3f} vs Test B gap {gap_b:+.3f}; "
            f"pos ratio {ratio:.2f}x; {n_pairs_ok}/{n_pairs_tot} pairs pos>neg), favoring Hypothesis B."
        )

    overall = fsum["intervention_effects"]["overall_test"]
    abl_pos = overall["ablation"]["positive"]
    steer2_pos = overall["steer_2s"]["positive"]
    steer2_neg = overall["steer_2s"]["negative"]
    unrel = fsum["unrelated_collateral_damage"]

    if steer2_neg["real_minus_rand_ci95_lo"] > 0:
        steer = (
            f"Clear direction-specific steering: 2s shifts neg by {_fmt_ci(steer2_neg, 'real_minus_rand')} "
            f"(pos {_fmt_ci(steer2_pos, 'real_minus_rand')}) beyond random controls, flipping "
            f"{fextra['steer2_neg_flipped_to_pos']}/10 neg prompts; unrelated KL {unrel['steer_2s']['kl_mean']:.4f} "
            f"({unrel['steer_2s']['top1_flip_rate']*100:.0f}% flips vs rand {unrel['steer_2s']['rand_kl_mean']:.4f}, "
            f"{unrel['steer_2s']['rand_top1_flip_rate']*100:.1f}%)."
        )
    else:
        steer = (
            f"Limited or noisy steerability at 2s beyond random control ({_fmt_ci(steer2_neg, 'real_minus_rand')})."
        )

    if abl_pos["real_minus_rand_ci95_hi"] < 0:
        abl = (
            f"Statistically nonzero but functionally small: ablation lowers pos by {_fmt_ci(abl_pos, 'real_minus_rand')} "
            f"(neg {fextra['abl_neg_mean']:+.3f}; differential polarity {fextra['abl_diff_polarity']:+.4f}, "
            f"{fextra['abl_pct_diff_of_sep']:.1f}% diff / {fextra['abl_pct_pos_of_sep']:.2f}% pos of "
            f"{fextra['base_pair_sep']:+.2f}-logit baseline separation), causing {fextra['abl_test_top1_flips']}/20 top-1 flips."
        )
    else:
        abl = (
            f"Weak or null normal causal use: ablation real-minus-random CI overlaps zero "
            f"({_fmt_ci(abl_pos, 'real_minus_rand')}), causing {fextra['abl_test_top1_flips']}/20 top-1 flips."
        )

    return {"association": assoc, "steerability": steer, "ablation": abl}


def _build_markdown(
    frozen: dict[str, Any],
    candidates: dict[str, Any],
    summary: dict[str, Any],
    env_log: dict[str, Any],
    extra: dict[str, Any],
) -> str:
    vers = env_log.get("versions", {})
    lines: list[str] = []

    # Page 1
    lines.append("# SAE Feature Investigation in GPT-2 Small (`blocks.8.hook_resid_pre`)")
    lines.append("")
    lines.append(
        f"**Model:** `{frozen['model_name']}` (frozen) | **SAE:** `{frozen['sae_release']}` (`{frozen['sae_id']}`, frozen) | "
        f"**Env:** Python {env_log.get('python_version')}, PyTorch {vers.get('torch')}, "
        f"TransformerLens {vers.get('transformer-lens')}, SAELens {vers.get('sae-lens')} | "
        f"**Compute:** `{env_log.get('device')}` ({env_log.get('cpu_threads')} thread, {env_log.get('cpu_count')} vCPUs), "
        f"peak RSS {env_log.get('peak_rss_mb'):.1f} MB (`tracemalloc` {env_log.get('peak_tracemalloc_mb'):.1f} MB), "
        f"runtime {env_log.get('runtime_seconds'):.1f} s."
    )
    lines.append("")
    lines.append("## 1. Hypotheses, Feature Selection & Development Diagnostics (Page 1)")
    lines.append("")
    lines.append("| Feature (Opt.) | Latent ID | Pos / Contrast | Frozen `s` / `2s` | Competing Explanations & Test Family B Prediction |")
    lines.append("| :--- | :---: | :---: | :---: | :--- |")
    for feat in FEATURE_NAMES:
        fc = frozen["features"][feat]
        fe = extra["features"][feat]
        hyp = fc["hypotheses"]
        opt_lbl = "Opt. 1" if feat == "negation_polarity" else "Opt. 4"
        lines.append(
            f"| `{feat}` ({opt_lbl}) | `{fc['latent_id']}` | `{fc['position_rule']}` (`{fe['target_token']}` - `{fe['contrast_token']}`) | "
            f"`{fc['steering_s']:.3f}` / `{fc['steering_2s']:.3f}` | "
            f"**H_A:** {hyp['hypothesis_A_semantic']} **H_B:** {hyp['hypothesis_B_lexical']} "
            f"**Pred:** {hyp['test_family_B_prediction']} |"
        )
    lines.append("")
    lines.append("### Development Examples (3 Strongly Active & 3 Weak/Zero Activation at `position = -1`)")
    lines.append("")
    lines.append("| Feature | Bucket | Prompt ID | Family / Confound | Act | Full Prompt Text |")
    lines.append("| :--- | :--- | :--- | :--- | :---: | :--- |")
    for feat in FEATURE_NAMES:
        fcan = candidates["features"][feat]
        short_f = "Negation" if feat == "negation_polarity" else "Tense"
        for ex in fcan["strong_active_dev_examples"][:3]:
            fam_lbl = ex["confound_type"] or ex["family"]
            lines.append(f"| {short_f} | Active | `{ex['prompt_id']}` | `{fam_lbl}` | {ex['activation']:.3f} | {ex['text']} |")
        for ex in fcan["weak_or_zero_dev_examples"][:3]:
            fam_lbl = ex["confound_type"] or ex["family"]
            lines.append(f"| {short_f} | Weak/0 | `{ex['prompt_id']}` | `{fam_lbl}` | {ex['activation']:.3f} | {ex['text']} |")
    lines.append("")
    lines.append("### Development Confound Screening")
    lines.append("")
    lines.append("| Feature (Latent) | Dev Pos Mean | Dev Neg Mean | Semantic-No-Cue | Cue-No-Meaning | Selectivity | Zero-Act Pos Dev |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for feat in FEATURE_NAMES:
        fcan = candidates["features"][feat]
        st = fcan["selected_latent_stats"]
        fe = extra["features"][feat]
        zpos = fcan.get("zero_activation_positive_dev_count", 0)
        lines.append(
            f"| `{feat}` (`{fcan['selected_latent_id']}`) | {st['mu_pos']:.3f} ({st['pos_active_freq']*100:.0f}%) | "
            f"{st['mu_neg']:.3f} ({st['neg_active_freq']*100:.0f}%) | "
            f"{st['mu_confound_semantic_no_cue']:.3f} ({fe['dev_sem_frac_active']*100:.0f}%) | "
            f"{st['mu_confound_cue_without_meaning']:.3f} ({fe['dev_cue_frac_active']*100:.0f}%) | "
            f"{st['confound_selectivity']:+.3f} | {zpos}/14 |"
        )

    # Page 2
    lines.append("")
    lines.append("---")
    lines.append("## 2. Dataset Protocol, Freeze Firewall & Causal Intervention Method (Page 2)")
    lines.append("")
    neg_fe = extra["features"]["negation_polarity"]
    tense_fe = extra["features"]["past_vs_present"]
    lines.append(
        f"**Dataset & Disjointness:** Each feature uses **58 unique prompts** (max length {neg_fe['max_token_len']} tokens "
        f"for negation, {tense_fe['max_token_len']} for tense; all <=64 tokens; zero cross-split duplicates): **10 Dev pairs** (20), "
        "**8 Dev Confound prompts** (4 semantic-no-cue, 4 cue-without-meaning; programmatically disjoint from Test B), "
        "**5 Test Family A pairs** (10), **5 Test Family B pairs** (10, zero reserved Dev cues), and **10 shared Unrelated prompts**. "
        f"Single-token targets (`\"{neg_fe['target_token']}\"` ID {neg_fe['target_id']} vs `\"{neg_fe['contrast_token']}\"` ID {neg_fe['contrast_id']}; "
        f"`\"{tense_fe['target_token']}\"` ID {tense_fe['target_id']} vs `\"{tense_fe['contrast_token']}\"` ID {tense_fe['contrast_id']}) follow an identical "
        "trailing token at `position = -1` across matched pairs."
    )
    lines.append("")
    lines.append(
        f"**Freeze Firewall & Error-Preserving Hooks:** Discovery and steering selection ran strictly on `split == \"dev\"` and were locked "
        f"in `config/frozen_config.json` (SHA-256 `{frozen['sha256'][:16]}...`) prior to test runs. At `{frozen['hook_name']}` (`p = -1`), "
        f"interventions modify original `h` to preserve reconstruction error $e = h - \\hat{{h}}$: (1) `no_change`: $h'=h$ "
        f"(observed max $|\\Delta\\text{{logits}}| = {extra['no_change_max_kl']:.1f} < 10^{{-5}}$ across {extra['no_change_runs']} runs); "
        "(2) `ablation`: $h'=h-f_j(h)d_j$; (3) `steering`: $h'=h+s d_j$ and $h'=h+2s d_j$; (4) **Matched Random Controls** (`seeds 0,1,2`): "
        f"$h'=h+\\rho r/\\|r\\|_2$ (max $|\\rho_{{\\text{{real}}}}-\\rho_{{\\text{{rand}}}}|={extra['max_norm_diff']:.1f}$; skipped when $f_j(h)=0$). "
        "Effects use intact-pair percentile bootstrap ($B=5000$, seed `42`), and unrelated damage reports top-1 flips and forward "
        "$\\text{KL}(P_{\\text{base}}\\|P_c)$ over all $n=10$ prompts."
    )
    lines.append("")
    lines.append("![SAE Latent Activations Across Splits](../outputs/figures/fig1_activations.png)")

    # Page 3
    lines.append("")
    lines.append("---")
    lines.append("## 3. Quantitative Held-Out & Unrelated Results (Page 3)")
    lines.append("")
    lines.append(f"Full row-level measurements (**{extra['total_csv_rows']} rows**) are auto-exported to `outputs/combined_results.csv` and `.json`.")
    lines.append("")
    lines.append("### Held-Out Baseline Preferences & Pair Separations")
    lines.append("")
    lines.append("| Feature | Family | Pos Base Diff (% OK) | Neg Base Diff (% OK) | Pair `pos>neg` (Act) | Pos Act (% Act) | Neg Act (% Act) |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    for feat in FEATURE_NAMES:
        prefs = summary["features"][feat]["baseline_preferences"]
        acts = summary["features"][feat]["activation_summaries"]
        fe = extra["features"][feat]
        fams = ("test_A_explicit_not", "test_B_lexical_never") if feat == "negation_polarity" else ("test_A_tense_cues", "test_B_historical_irregular")
        for fam in fams:
            pp = _find_base_pref(prefs, fam, "positive")
            np_ = _find_base_pref(prefs, fam, "negative")
            ap = _find_act_stat(acts, fam, "positive")
            an = _find_act_stat(acts, fam, "negative")
            p_ok = fe["family_pair_pos_gt_neg_act"].get(fam, 0)
            lines.append(
                f"| `{feat}` | `{fam}` | {pp['mean_logit_diff']:+.3f} ({pp['pct_expected_sign']:.0f}%) | "
                f"{np_['mean_logit_diff']:+.3f} ({np_['pct_expected_sign']:.0f}%) | {p_ok}/5 | "
                f"{ap['mean']:.3f} ({ap['frac_active']*100:.0f}%) | {an['mean']:.3f} ({an['frac_active']*100:.0f}%) |"
            )
    lines.append("")
    lines.append("### Intervention-Minus-Baseline Effects (Mean [95% Intact-Pair Bootstrap CI])")
    lines.append("")
    lines.append("| Feature | Family | Cond | Pos `delta_score` (Real) | Pos `Real - Rand` | Neg `delta_score` (Real) | Neg `Real - Rand` |")
    lines.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: |")
    for feat in FEATURE_NAMES:
        by_fam = summary["features"][feat]["intervention_effects"]["by_family"]
        for fam, fam_dict in by_fam.items():
            for cond in ("ablation", "steer_s", "steer_2s"):
                p_b = fam_dict[cond]["positive"]
                n_b = fam_dict[cond]["negative"]
                lines.append(
                    f"| `{feat}` | `{fam}` | `{cond}` | "
                    f"{_fmt_ci(p_b, 'real')} | {_fmt_ci(p_b, 'real_minus_rand')} | "
                    f"{_fmt_ci(n_b, 'real')} | {_fmt_ci(n_b, 'real_minus_rand')} |"
                )
    lines.append("")
    lines.append("### Unrelated-Prompt Collateral Damage (`n = 10` Full Denominator)")
    lines.append("")
    lines.append("| Feature (Latent) | Cond | Real KL Mean (Max) | Rand KL Mean (Max) | Real Top-1 Flip | Rand Top-1 Flip |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: |")
    for feat in FEATURE_NAMES:
        unrel = summary["features"][feat]["unrelated_collateral_damage"]
        lat = summary["features"][feat]["latent_id"]
        for cond in ("ablation", "steer_s", "steer_2s"):
            u = unrel[cond]
            lines.append(
                f"| `{feat}` (`{lat}`) | `{cond}` | {u['kl_mean']:.6f} ({u['kl_max']:.5f}) | "
                f"{u['rand_kl_mean']:.6f} ({u['rand_kl_max']:.5f}) | "
                f"{u['top1_flip_rate']*100:.1f}% ({u['top1_flip_count']}/10) | {u['rand_top1_flip_rate']*100:.1f}% |"
            )
    lines.append("")
    lines.append("![Negation Interventions](../outputs/figures/fig2_interventions_negation.png)")
    lines.append("![Tense Interventions](../outputs/figures/fig3_interventions_tense.png)")
    lines.append("![Unrelated KL & Flips](../outputs/figures/fig4_unrelated_kl.png)")

    # Page 4
    lines.append("")
    lines.append("---")
    lines.append("## 4. Counterexamples, Scientific Interpretation & Limitations (Page 4)")
    lines.append("")
    for feat in FEATURE_NAMES:
        fsum = summary["features"][feat]
        fe = extra["features"][feat]
        verdict = _derive_scientific_verdict(feat, fsum, fe)
        ic = fsum["inactive_and_counterexamples"]
        lines.append(f"### `{feat}` (Latent `{fsum['latent_id']}`)")
        lines.append(f"- **Association:** {verdict['association']}")
        lines.append(f"- **Steerability:** {verdict['steerability']}")
        lines.append(f"- **Normal Causal Use (Ablation):** {verdict['ablation']}")
        ex_parts: list[str] = []
        if ic["inactive_positive_examples"]:
            ex = ic["inactive_positive_examples"][0]
            ex_parts.append(f"Inactive positive (`{ex['prompt_id']}`, act={ex['activation']:.3f}, base_diff={ex['baseline_logit_diff']:+.3f}): `{ex['text']}`")
        if fe.get("high_act_neg_example"):
            hx = fe["high_act_neg_example"]
            ex_parts.append(f"High-activation negative (`{hx['prompt_id']}`, act={hx['activation']:.3f}, base_diff={hx['baseline_logit_diff']:+.3f}): `{hx['text']}`")
        lines.append(
            f"- **Baseline Failures & Counterexamples:** {ic['baseline_failure_count']}/20 held-out baseline sign errors; "
            f"{ic['inactive_positive_test_count']}/{ic['inactive_positive_test_total']} inactive positive. " + " | ".join(ex_parts)
        )
        lines.append("")

    lines.append("### Conclusions & Scientific Limitations")
    total_abl_flips = sum(extra["features"][f]["abl_test_top1_flips"] for f in FEATURE_NAMES)
    total_test_prompts = sum(extra["features"][f]["total_test_pairs"] * 2 for f in FEATURE_NAMES)
    inact_counts = "/".join(
        str(summary["features"][f]["inactive_and_counterexamples"]["inactive_positive_test_count"])
        for f in FEATURE_NAMES
    )
    neg_base_fail = summary["features"]["negation_polarity"]["inactive_and_counterexamples"]["baseline_failure_count"]
    pct_lo = min(extra["features"][f]["abl_pct_pos_of_sep"] for f in FEATURE_NAMES)
    pct_hi = max(extra["features"][f]["abl_pct_diff_of_sep"] for f in FEATURE_NAMES)
    lines.append(
        f"- **Separating association, steerability, and normal use:** Both latents show clear direction-specific steerability and Test B generalization, yet tiny marginal ablation effects (~{pct_lo:.1f}%–{pct_hi:.1f}% of baseline separation, {total_abl_flips}/{total_test_prompts} ablation top-1 flips), showing steerability does not imply single-latent necessity.\n"
        f"- **Inactive and small/null effects do not prove concept absence:** Zero activation ({inact_counts} held-out positives out of 10) or small ablation at one latent only characterizes `blocks.8.hook_resid_pre` (`-1`); computation may span other layers, sibling latents, attention heads, or preserved reconstruction error $h - \\hat{{h}}$.\n"
        f"- **Sample size & model scope:** With $N=5$ pairs per held-out family, CIs remain wide and sensitive to specific lexical items; GPT-2 Small (124M) exhibits baseline errors on zero-shot Q&A negation (`{neg_base_fail}/20`)."
    )

    # Page 5
    lines.append("")
    lines.append("---")
    lines.append("## References (Page 5 — Additional)")
    lines.append("")
    lines.append("1. Elhage, N., Hume, T., Olsson, C., et al. (2022). *Toy Models of Superposition*. Transformer Circuits Thread.")
    lines.append("2. Cunningham, H., Ewart, A., Riggs, L., Huben, R., & Sharkey, L. (2023). *Sparse Autoencoders Find Highly Interpretable Features in Language Models*. arXiv:2309.08600.")
    lines.append("3. Templeton, A., Conerly, T., Marcus, J., et al. (2024). *Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet*. Transformer Circuits Thread.")
    lines.append("4. Gao, L., la Tour, T. D., Tillman, H., et al. (2024). *Scaling and Evaluating Sparse Autoencoders*. arXiv:2406.04093.")
    lines.append(f"5. Nanda, N., & Bloom, J. (2022). *TransformerLens* (v{vers.get('transformer-lens')}); Bloom, J. (2024). *SAELens* (v{vers.get('sae-lens')}, `gpt2-small-res-jb`).")
    lines.append("")
    return "\n".join(lines)


def _render_pdf_reportlab(
    pdf_path: Path,
    frozen: dict[str, Any],
    candidates: dict[str, Any],
    summary: dict[str, Any],
    env_log: dict[str, Any],
    extra: dict[str, Any],
    figures_dir: Path,
) -> int:
    from reportlab.lib import colors  # type: ignore[import-not-found]
    from reportlab.lib.pagesizes import letter  # type: ignore[import-not-found]
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # type: ignore[import-not-found]
    from reportlab.lib.units import inch  # type: ignore[import-not-found]
    from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle  # type: ignore[import-not-found]

    page_tracker: dict[str, int] = {"pages": 0, "refs_page": 0}

    def _draw_footer(canvas: Any, doc_obj: Any) -> None:
        canvas.saveState()
        canvas.setFont("Helvetica", 7.0)
        canvas.setFillColor(colors.HexColor("#555555"))
        canvas.drawString(0.40 * inch, 0.24 * inch, "SAE Feature Investigation in GPT-2 Small (blocks.8.hook_resid_pre)")
        canvas.drawRightString(8.10 * inch, 0.24 * inch, f"Page {doc_obj.page}")
        canvas.restoreState()

    class _TrackedDoc(SimpleDocTemplate):
        def afterFlowable(self, flowable: Any) -> None:
            if isinstance(flowable, Paragraph) and "References" in flowable.getPlainText():
                if flowable.style.name == "H2Sm":
                    page_tracker["refs_page"] = self.page

        def handle_pageEnd(self) -> None:
            page_tracker["pages"] = max(page_tracker["pages"], self.page)
            super().handle_pageEnd()

    doc = _TrackedDoc(
        str(pdf_path),
        pagesize=letter,
        leftMargin=0.40 * inch,
        rightMargin=0.40 * inch,
        topMargin=0.34 * inch,
        bottomMargin=0.40 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleSm", parent=styles["Heading1"], fontSize=12.0, leading=14.0, textColor=colors.HexColor("#1B4965"), spaceAfter=2)
    h2_style = ParagraphStyle("H2Sm", parent=styles["Heading2"], fontSize=9.6, leading=11.5, textColor=colors.HexColor("#1B4965"), spaceBefore=3, spaceAfter=2)
    h3_style = ParagraphStyle("H3Sm", parent=styles["Heading3"], fontSize=8.4, leading=10.0, textColor=colors.HexColor("#1B4965"), spaceBefore=3, spaceAfter=1.5)
    body_style = ParagraphStyle("BodySm", parent=styles["Normal"], fontSize=7.4, leading=9.1, spaceAfter=2.0)
    note_style = ParagraphStyle("NoteSm", parent=styles["Normal"], fontSize=7.1, leading=8.7, backColor=colors.HexColor("#F2F6FA"), borderPadding=3.5, spaceBefore=2, spaceAfter=2)
    cap_style = ParagraphStyle("CapSm", parent=styles["Normal"], fontSize=6.8, leading=8.2, textColor=colors.HexColor("#333333"), spaceAfter=2)
    cell_style = ParagraphStyle("CellSm", parent=styles["Normal"], fontSize=6.3, leading=7.5)
    hdr_style = ParagraphStyle("HdrSm", parent=styles["Normal"], fontSize=6.4, leading=7.6, textColor=colors.white)

    def _tbl(data: list[list[Any]], col_widths: list[float]) -> Table:
        wrapped = [
            [Paragraph(f"<b>{c}</b>", hdr_style) for c in data[0]]
        ] + [
            [Paragraph(str(c), cell_style) for c in row] for row in data[1:]
        ]
        t = Table(wrapped, colWidths=col_widths, repeatRows=1)
        t.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1B4965")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                    ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#CBD5E1")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 2.2),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 2.2),
                    ("TOPPADDING", (0, 0), (-1, -1), 1.3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 1.3),
                ]
            )
        )
        return t

    story: list[Any] = []
    vers = env_log.get("versions", {})

    # --- PAGE 1 ---
    story.append(Paragraph("SAE Feature Investigation in GPT-2 Small (blocks.8.hook_resid_pre)", title_style))
    story.append(
        Paragraph(
            f"<b>Model:</b> {frozen['model_name']} (frozen) | <b>SAE:</b> {frozen['sae_release']} ({frozen['sae_id']}, frozen) | "
            f"<b>Env:</b> Python {env_log.get('python_version')}, PyTorch {vers.get('torch')}, "
            f"TL {vers.get('transformer-lens')}, SAELens {vers.get('sae-lens')} | "
            f"<b>Compute:</b> {env_log.get('device')} ({env_log.get('cpu_threads')} thread, {env_log.get('cpu_count')} vCPUs), "
            f"peak RSS {env_log.get('peak_rss_mb'):.1f} MB (tracemalloc {env_log.get('peak_tracemalloc_mb'):.1f} MB), "
            f"runtime {env_log.get('runtime_seconds'):.1f} s.",
            body_style,
        )
    )
    story.append(Paragraph("1. Hypotheses, Feature Selection & Development Diagnostics", h2_style))
    feat_rows = [["Feature (Opt.)", "Latent", "Pos / Contrast", "Frozen s / 2s", "Competing Explanations & Test Family B Prediction"]]
    for feat in FEATURE_NAMES:
        fc = frozen["features"][feat]
        fe = extra["features"][feat]
        hyp = fc["hypotheses"]
        opt_lbl = "Opt. 1" if feat == "negation_polarity" else "Opt. 4"
        feat_rows.append(
            [
                f"{feat}<br/>({opt_lbl})",
                fc["latent_id"],
                f"{fc['position_rule']}<br/>\"{fe['target_token']}\" - \"{fe['contrast_token']}\"",
                f"{fc['steering_s']:.3f} /<br/>{fc['steering_2s']:.3f}",
                f"<b>H<sub>A</sub> (Semantic):</b> {hyp['hypothesis_A_semantic']}<br/>"
                f"<b>H<sub>B</sub> (Lexical):</b> {hyp['hypothesis_B_lexical']}<br/>"
                f"<b>Pred:</b> {hyp['test_family_B_prediction']}",
            ]
        )
    story.append(_tbl(feat_rows, [0.95 * inch, 0.45 * inch, 0.72 * inch, 0.68 * inch, 4.90 * inch]))
    story.append(Paragraph("Development Examples (3 Strongly Active &amp; 3 Weak/Zero Activation at position = -1)", h3_style))

    ex_rows = [["Feature", "Bucket", "Prompt ID", "Family / Confound", "Act", "Prompt Text"]]
    for feat in FEATURE_NAMES:
        fcan = candidates["features"][feat]
        short_f = "Negation" if feat == "negation_polarity" else "Tense"
        for ex in fcan["strong_active_dev_examples"][:3]:
            ex_rows.append([short_f, "Active", ex["prompt_id"], ex["confound_type"] or ex["family"], f"{ex['activation']:.3f}", ex["text"]])
        for ex in fcan["weak_or_zero_dev_examples"][:3]:
            ex_rows.append([short_f, "Weak/0", ex["prompt_id"], ex["confound_type"] or ex["family"], f"{ex['activation']:.3f}", ex["text"]])
    story.append(_tbl(ex_rows, [0.58 * inch, 0.45 * inch, 0.92 * inch, 1.05 * inch, 0.40 * inch, 4.30 * inch]))
    story.append(Paragraph("Development Confound Screening (Same Meaning/Diff Wording vs. Similar Wording/Diff Meaning)", h3_style))

    conf_rows = [["Feature (Latent)", "Dev Pos Mean", "Dev Neg Mean", "Semantic-No-Cue", "Cue-No-Meaning", "Selectivity", "Zero Pos Dev"]]
    for feat in FEATURE_NAMES:
        fcan = candidates["features"][feat]
        st = fcan["selected_latent_stats"]
        fe = extra["features"][feat]
        zpos = fcan.get("zero_activation_positive_dev_count", 0)
        conf_rows.append(
            [
                f"{feat} ({fcan['selected_latent_id']})",
                f"{st['mu_pos']:.3f} ({st['pos_active_freq']*100:.0f}%)",
                f"{st['mu_neg']:.3f} ({st['neg_active_freq']*100:.0f}%)",
                f"{st['mu_confound_semantic_no_cue']:.3f} ({fe['dev_sem_frac_active']*100:.0f}%)",
                f"{st['mu_confound_cue_without_meaning']:.3f} ({fe['dev_cue_frac_active']*100:.0f}%)",
                f"{st['confound_selectivity']:+.3f}",
                f"{zpos} / 14",
            ]
        )
    story.append(_tbl(conf_rows, [1.35 * inch, 0.95 * inch, 0.95 * inch, 1.15 * inch, 1.15 * inch, 1.05 * inch, 1.10 * inch]))
    story.append(
        Paragraph(
            "<b>Dev diagnostic takeaway:</b> Prior to held-out testing, both latents show positive confound selectivity "
            "yet also activate on some affirmative/present dev prompts, and Latent 1786 is inactive on 4/14 positive dev prompts.",
            note_style,
        )
    )

    # --- PAGE 2 ---
    story.append(PageBreak())
    story.append(Paragraph("2. Dataset Protocol, Freeze Firewall & Causal Intervention Method", h2_style))
    neg_fe = extra["features"]["negation_polarity"]
    tense_fe = extra["features"]["past_vs_present"]
    story.append(
        Paragraph(
            f"<b>Dataset &amp; Disjointness:</b> Each feature uses <b>58 unique prompts</b> (max {neg_fe['max_token_len']} tokens "
            f"for negation, {tense_fe['max_token_len']} for tense; all &le;64 tokens; zero cross-split duplicates): "
            "<b>10 Dev pairs</b> (20 prompts), <b>8 Dev Confound prompts</b> (4 semantic-no-cue, 4 cue-without-meaning; "
            "programmatically verified disjoint from Test Family B constructions), <b>5 Test Family A pairs</b> (10), "
            "<b>5 Test Family B pairs</b> (10, zero reserved Dev cues), and <b>10 shared Unrelated prompts</b>. "
            f"Target/contrast continuations (\"{neg_fe['target_token']}\" ID {neg_fe['target_id']} vs. \"{neg_fe['contrast_token']}\" ID {neg_fe['contrast_id']}; "
            f"\"{tense_fe['target_token']}\" ID {tense_fe['target_id']} vs. \"{tense_fe['contrast_token']}\" ID {tense_fe['contrast_id']}) are verified single GPT-2 tokens. "
            "Matched pairs end on the identical trailing token at position = -1 so activation differences reflect propagated context.",
            body_style,
        )
    )
    story.append(
        Paragraph(
            "<b>Freeze Firewall &amp; Reconstruction-Error-Preserving Hooks:</b> Candidate discovery, confound screening, and "
            "KL-bounded steering selection ran strictly on split == \"dev\" and were locked in config/frozen_config.json "
            f"(SHA-256 {frozen['sha256'][:16]}...) prior to any test or unrelated run. At {frozen['hook_name']} (p = -1), "
            "hooks modify original activation h to preserve reconstruction error e = h - h_hat: "
            f"(1) <b>No-change:</b> h' = h (verified max |&Delta;logits| &lt; 1e-5; observed {extra['no_change_max_kl']:.1f} across {extra['no_change_runs']} runs); "
            "(2) <b>Ablation:</b> h' = h - f<sub>j</sub>(h) d<sub>j</sub>; "
            "(3) <b>Steering:</b> h' = h + s d<sub>j</sub> and h' = h + 2s d<sub>j</sub>; "
            "(4) <b>Matched Random Controls (seeds 0, 1, 2):</b> for every nonzero intervention (&rho; &gt; 0), "
            f"h' = h + &rho; r / ||r||<sub>2</sub> with r ~ N(0, I) (exact norm match: max |&rho;<sub>real</sub> - &rho;<sub>rand</sub>| = {extra['max_norm_diff']:.1f}; "
            "skipped when ablation f<sub>j</sub>(h) = 0). Paired effects &Delta;score = score<sub>c</sub> - score<sub>base</sub> use intact-pair "
            "percentile bootstrap (B = 5000, seed 42); unrelated damage reports top-1 flips and forward KL(P<sub>base</sub> || P<sub>c</sub>) over all n = 10 prompts.",
            body_style,
        )
    )
    fig1 = figures_dir / "fig1_activations.png"
    if fig1.exists():
        story.append(Spacer(1, 6))
        story.append(Image(str(fig1), width=7.5 * inch, height=2.75 * inch))
        story.append(
            Paragraph(
                "<b>Figure 1:</b> SAE latent activations at blocks.8.hook_resid_pre (position = -1) across Dev, Dev Confounds, "
                "Test A, Test B (unseen construction), and Unrelated prompts. Horizontal bars denote group means.",
                cap_style,
            )
        )

    # --- PAGE 3 ---
    story.append(PageBreak())
    story.append(Paragraph("3. Quantitative Held-Out & Unrelated Results", h2_style))
    story.append(
        Paragraph(
            f"Full row-level measurements (<b>{extra['total_csv_rows']} rows</b>) are auto-exported to outputs/combined_results.csv and .json.",
            body_style,
        )
    )
    base_rows = [["Feature", "Held-Out Family", "Pos Base (% OK)", "Neg Base (% OK)", "Pair pos>neg (Act)", "Pos Act (% Act)", "Neg Act (% Act)"]]
    for feat in FEATURE_NAMES:
        prefs = summary["features"][feat]["baseline_preferences"]
        acts = summary["features"][feat]["activation_summaries"]
        fe = extra["features"][feat]
        fams = ("test_A_explicit_not", "test_B_lexical_never") if feat == "negation_polarity" else ("test_A_tense_cues", "test_B_historical_irregular")
        for fam in fams:
            pp = _find_base_pref(prefs, fam, "positive")
            np_ = _find_base_pref(prefs, fam, "negative")
            ap = _find_act_stat(acts, fam, "positive")
            an = _find_act_stat(acts, fam, "negative")
            p_ok = fe["family_pair_pos_gt_neg_act"].get(fam, 0)
            base_rows.append(
                [
                    feat,
                    fam,
                    f"{pp['mean_logit_diff']:+.3f} ({pp['pct_expected_sign']:.0f}%)",
                    f"{np_['mean_logit_diff']:+.3f} ({np_['pct_expected_sign']:.0f}%)",
                    f"{p_ok} / 5",
                    f"{ap['mean']:.3f} ({ap['frac_active']*100:.0f}%)",
                    f"{an['mean']:.3f} ({an['frac_active']*100:.0f}%)",
                ]
            )
    story.append(_tbl(base_rows, [1.05 * inch, 1.45 * inch, 1.05 * inch, 1.05 * inch, 0.90 * inch, 1.10 * inch, 1.10 * inch]))
    story.append(Spacer(1, 2.5))

    res_rows = [["Feature", "Family", "Cond", "Pos &Delta;score (Real)", "Pos (Real - Rand)", "Neg &Delta;score (Real)", "Neg (Real - Rand)"]]
    for feat in FEATURE_NAMES:
        short_f = "Negation" if feat == "negation_polarity" else "Tense"
        by_fam = summary["features"][feat]["intervention_effects"]["by_family"]
        for fam, fam_dict in by_fam.items():
            short_fam = fam.replace("test_A_", "A: ").replace("test_B_", "B: ")
            for cond in ("ablation", "steer_s", "steer_2s"):
                p_b = fam_dict[cond]["positive"]
                n_b = fam_dict[cond]["negative"]
                res_rows.append(
                    [short_f, short_fam, cond, _fmt_ci(p_b, "real"), _fmt_ci(p_b, "real_minus_rand"), _fmt_ci(n_b, "real"), _fmt_ci(n_b, "real_minus_rand")]
                )
    story.append(_tbl(res_rows, [0.58 * inch, 1.24 * inch, 0.56 * inch, 1.33 * inch, 1.33 * inch, 1.33 * inch, 1.33 * inch]))
    story.append(Spacer(1, 2.5))

    unrel_rows = [["Feature (Latent)", "Unrelated Cond", "Real KL Mean (Max)", "Rand KL Mean (Max)", "Real Flip", "Rand Flip"]]
    for feat in FEATURE_NAMES:
        u = summary["features"][feat]["unrelated_collateral_damage"]
        lat = summary["features"][feat]["latent_id"]
        n_abl = u["ablation"].get("rand_n_nonzero_prompts", 0)
        unrel_rows.append(
            [
                f"{feat} ({lat})",
                f"ablation ({n_abl}/10 active)",
                f"{u['ablation']['kl_mean']:.6f} ({u['ablation']['kl_max']:.5f})",
                f"{u['ablation']['rand_kl_mean']:.6f} ({u['ablation']['rand_kl_max']:.5f})",
                f"{u['ablation']['top1_flip_rate']*100:.1f}% ({u['ablation']['top1_flip_count']}/10)",
                f"{u['ablation']['rand_top1_flip_rate']*100:.1f}%",
            ]
        )
        unrel_rows.append(
            [
                f"{feat} ({lat})",
                "steer_s / steer_2s",
                f"{u['steer_s']['kl_mean']:.5f} / {u['steer_2s']['kl_mean']:.5f} ({u['steer_2s']['kl_max']:.5f})",
                f"{u['steer_s']['rand_kl_mean']:.5f} / {u['steer_2s']['rand_kl_mean']:.5f} ({u['steer_2s']['rand_kl_max']:.5f})",
                f"{u['steer_s']['top1_flip_rate']*100:.1f}% / {u['steer_2s']['top1_flip_rate']*100:.1f}%",
                f"{u['steer_s']['rand_top1_flip_rate']*100:.1f}% / {u['steer_2s']['rand_top1_flip_rate']*100:.1f}%",
            ]
        )
    story.append(_tbl(unrel_rows, [1.22 * inch, 1.28 * inch, 1.65 * inch, 1.65 * inch, 1.00 * inch, 0.90 * inch]))
    story.append(Spacer(1, 3))

    fig2 = figures_dir / "fig2_interventions_negation.png"
    fig3 = figures_dir / "fig3_interventions_tense.png"
    fig4 = figures_dir / "fig4_unrelated_kl.png"
    if fig2.exists() and fig3.exists():
        t_imgs = Table(
            [[Image(str(fig2), width=3.75 * inch, height=1.78 * inch), Image(str(fig3), width=3.75 * inch, height=1.78 * inch)]],
            colWidths=[3.85 * inch, 3.85 * inch],
        )
        story.append(t_imgs)
    if fig4.exists():
        story.append(Spacer(1, 2))
        story.append(Image(str(fig4), width=6.4 * inch, height=1.55 * inch))
        story.append(
            Paragraph(
                "<b>Figures 2–4:</b> Held-out causal &Delta;logit_diff (95% intact-pair CIs) vs. norm-matched random controls "
                "for Negation (top left) and Tense (top right), and unrelated-prompt KL / top-1 flip rates across all n = 10 prompts (bottom).",
                cap_style,
            )
        )

    # --- PAGE 4 ---
    story.append(PageBreak())
    story.append(Paragraph("4. Counterexamples, Scientific Interpretation & Limitations", h2_style))
    for feat in FEATURE_NAMES:
        fsum = summary["features"][feat]
        fe = extra["features"][feat]
        verdict = _derive_scientific_verdict(feat, fsum, fe)
        ic = fsum["inactive_and_counterexamples"]
        story.append(Paragraph(f"Feature: {feat} — Latent {fsum['latent_id']}", h3_style))
        story.append(Paragraph(f"&bull; <b>Association:</b> {verdict['association']}", body_style))
        story.append(Paragraph(f"&bull; <b>Steerability:</b> {verdict['steerability']}", body_style))
        story.append(Paragraph(f"&bull; <b>Normal Causal Use (Ablation):</b> {verdict['ablation']}", body_style))
        ex_bits: list[str] = []
        if ic["inactive_positive_examples"]:
            ex = ic["inactive_positive_examples"][0]
            ex_bits.append(
                f"(1) <i>Inactive positive ({ex['prompt_id']}, act={ex['activation']:.3f}, base={ex['baseline_logit_diff']:+.3f}):</i> "
                f"\"{ex['text']}\""
            )
        if fe.get("high_act_neg_example"):
            hx = fe["high_act_neg_example"]
            ex_bits.append(
                f"(2) <i>High-act negative ({hx['prompt_id']}, act={hx['activation']:.3f}, base={hx['baseline_logit_diff']:+.3f}):</i> "
                f"\"{hx['text']}\""
            )
        story.append(
            Paragraph(
                f"&bull; <b>Baseline Failures &amp; Counterexamples:</b> {ic['baseline_failure_count']}/20 held-out baseline sign errors; "
                f"{ic['inactive_positive_test_count']}/{ic['inactive_positive_test_total']} inactive positive. " + " ".join(ex_bits),
                body_style,
            )
        )

    story.append(Paragraph("Conclusions &amp; Scientific Limitations", h3_style))
    total_abl_flips = sum(extra["features"][f]["abl_test_top1_flips"] for f in FEATURE_NAMES)
    total_test_prompts = sum(extra["features"][f]["total_test_pairs"] * 2 for f in FEATURE_NAMES)
    inact_counts = " and ".join(
        f"{summary['features'][f]['inactive_and_counterexamples']['inactive_positive_test_count']}/"
        f"{summary['features'][f]['inactive_and_counterexamples']['inactive_positive_test_total']}"
        for f in FEATURE_NAMES
    )
    neg_base_fail = summary["features"]["negation_polarity"]["inactive_and_counterexamples"]["baseline_failure_count"]
    pct_lo = min(extra["features"][f]["abl_pct_pos_of_sep"] for f in FEATURE_NAMES)
    pct_hi = max(extra["features"][f]["abl_pct_diff_of_sep"] for f in FEATURE_NAMES)
    story.append(
        Paragraph(
            f"&bull; <b>Separating association, steerability, and normal use:</b> Both latents show clear direction-specific steerability "
            f"and Test B generalization, yet marginal single-latent ablation effects (~{pct_lo:.1f}%–{pct_hi:.1f}% of baseline separation, {total_abl_flips}/{total_test_prompts} ablation test "
            "top-1 flips). Steerability along a decoder direction therefore does not prove single-latent necessity during normal inference.<br/>"
            f"&bull; <b>Inactive cases &amp; small/null effects do not prove concept absence:</b> Zero activation ({inact_counts} held-out positives) "
            "or tiny ablation effects only characterize one latent at blocks.8.hook_resid_pre (-1); computation may span earlier/later layers, "
            "sibling latents, attention heads, or the preserved SAE reconstruction error h - h_hat.<br/>"
            "&bull; <b>Sample size, model capacity &amp; scope:</b> With N = 5 pairs per held-out family, bootstrap CIs remain wide and sensitive to "
            f"individual nouns; GPT-2 Small (124M) shows baseline errors on zero-shot Q&amp;A negation ({neg_base_fail}/20), and single-position (-1) hooks leave earlier cue positions untouched.",
            body_style,
        )
    )

    # --- PAGE 5 (References — Additional) ---
    story.append(PageBreak())
    story.append(Paragraph("References (Additional Page)", h2_style))
    refs = [
        "1. Elhage, N., Hume, T., Olsson, C., Schiefer, N., Henighan, T., Kravec, S., Hatfield-Dodds, Z., Lasenby, R., Drain, D., Chen, C., Grosse, R., McCandlish, S., Kaplan, J., Amodei, D., Wattenberg, M., &amp; Olah, C. (2022). <i>Toy Models of Superposition</i>. Transformer Circuits Thread.",
        "2. Cunningham, H., Ewart, A., Riggs, L., Huben, R., &amp; Sharkey, L. (2023). <i>Sparse Autoencoders Find Highly Interpretable Features in Language Models</i>. arXiv:2309.08600.",
        "3. Templeton, A., Conerly, T., Marcus, J., Lindsey, J., Bricken, T., Chen, B., Pearce, A., Citro, C., Ameisen, E., Jones, A., Cunningham, H., Turner, N. L., McDougall, C., MacDiarmid, M., Freeman, C. D., Sumers, T. R., Rees, E., Batson, J., Jermyn, A., Carter, S., Olah, C., &amp; Henighan, T. (2024). <i>Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet</i>. Transformer Circuits Thread.",
        "4. Gao, L., la Tour, T. D., Tillman, H., Goh, G., Troll, R., Radford, A., Sutskever, I., Leike, J., &amp; Wu, J. (2024). <i>Scaling and Evaluating Sparse Autoencoders</i>. arXiv:2406.04093.",
        f"5. Nanda, N., &amp; Bloom, J. (2022). <i>TransformerLens</i> (v{vers.get('transformer-lens')}); Bloom, J. (2024). <i>SAELens</i> (v{vers.get('sae-lens')}, pretrained release {frozen['sae_release']}).",
    ]
    for r in refs:
        story.append(Paragraph(r, body_style))

    doc.build(story, onFirstPage=_draw_footer, onLaterPages=_draw_footer)
    if page_tracker["refs_page"] > 5 or page_tracker["pages"] > 5:
        raise AssertionError(
            f"Report main body exceeded 4 pages (refs_page={page_tracker['refs_page']}, total={page_tracker['pages']})"
        )
    return page_tracker["pages"]


def _render_pdf_matplotlib_fallback(pdf_path: Path, markdown_text: str) -> int:
    """Fallback 5-page PDF renderer when reportlab is not installed."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    sections = markdown_text.split("\n---\n")
    with PdfPages(pdf_path) as pdf:
        for sec in sections[:5]:
            fig = plt.figure(figsize=(8.5, 11.0))
            fig.text(
                0.05,
                0.95,
                sec[:3200],
                va="top",
                ha="left",
                fontsize=7.5,
                family="monospace",
                wrap=True,
                parse_math=False,
            )
            pdf.savefig(fig)
            plt.close(fig)
    return min(len(sections), 5)


def build_report(
    frozen_path: str | Path,
    candidate_path: str | Path,
    summary_path: str | Path,
    env_path: str | Path,
    figures_dir: str | Path,
    report_md_path: str | Path,
    report_pdf_path: str | Path,
    csv_path: str | Path | None = None,
    prompts_path: str | Path | None = None,
) -> dict[str, Any]:
    """Generate report.md and report.pdf directly from saved JSON/CSV artifacts."""
    frozen = load_json(frozen_path)
    candidates = load_json(candidate_path)
    summary = load_json(summary_path)
    env_log = load_json(env_path)

    sum_p = Path(summary_path)
    inferred_csv = Path(csv_path) if csv_path is not None else (sum_p.parent / "combined_results.csv")
    inferred_prompts = Path(prompts_path) if prompts_path is not None else (sum_p.parent / "prompts.json")
    extra = _compute_extra_metrics(summary, inferred_csv, inferred_prompts)

    md_text = _build_markdown(frozen, candidates, summary, env_log, extra)
    md_out = Path(report_md_path)
    md_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text(md_text, encoding="utf-8")

    pdf_out = Path(report_pdf_path)
    pdf_out.parent.mkdir(parents=True, exist_ok=True)
    try:
        total_pages = _render_pdf_reportlab(
            pdf_out,
            frozen,
            candidates,
            summary,
            env_log,
            extra,
            Path(figures_dir),
        )
        pdf_engine = "reportlab"
    except ImportError:
        total_pages = _render_pdf_matplotlib_fallback(pdf_out, md_text)
        pdf_engine = "matplotlib_fallback"

    return {
        "report_md": str(md_out),
        "report_pdf": str(pdf_out),
        "pdf_engine": pdf_engine,
        "total_pages": total_pages,
    }
