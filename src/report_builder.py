"""Programmatic report generator producing <=4-page report.md and report.pdf (+ Page 5 refs)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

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


def _derive_scientific_verdict(feat: str, fsum: dict[str, Any]) -> dict[str, str]:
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

    if act_a_pos["mean"] <= 0:
        assoc_verdict = "Weak or inactive association on held-out positive prompts."
    elif gap_a <= 0.15 and gap_b <= 0.15:
        assoc_verdict = (
            f"Weak pos-vs-neg separation (Test A pos {act_a_pos['mean']:.3f} vs neg {act_a_neg['mean']:.3f}; "
            f"Test B pos {act_b_pos['mean']:.3f} vs neg {act_b_neg['mean']:.3f}), indicating broad template/context activity."
        )
    elif gap_b > 0.15 and ratio >= 0.5:
        assoc_verdict = (
            f"Separates positive vs negative across constructions (Test A {act_a_pos['mean']:.3f} vs {act_a_neg['mean']:.3f}; "
            f"Test B {act_b_pos['mean']:.3f} vs {act_b_neg['mean']:.3f}, ratio {ratio:.2f})."
        )
    else:
        assoc_verdict = (
            f"Construction-sensitive association (Test A gap {gap_a:+.3f} vs Test B gap {gap_b:+.3f}, "
            f"pos ratio {ratio:.2f}), favoring Hypothesis B."
        )

    overall = fsum["intervention_effects"]["overall_test"]
    abl_pos = overall["ablation"]["positive"]
    steer2_neg = overall["steer_2s"]["negative"]

    if abl_pos["real_minus_rand_ci95_hi"] < 0:
        ablation_verdict = (
            f"Normal causal use supported: ablation lowers positive logit diff beyond random control "
            f"({_fmt_ci(abl_pos, 'real_minus_rand')})."
        )
    else:
        ablation_verdict = (
            f"Weak or null normal causal use: ablation real-minus-random CI overlaps zero "
            f"({_fmt_ci(abl_pos, 'real_minus_rand')})."
        )

    if steer2_neg["real_minus_rand_ci95_lo"] > 0:
        steer_verdict = (
            f"Steerable: 2s steering shifts negative prompts toward target beyond random control "
            f"({_fmt_ci(steer2_neg, 'real_minus_rand')})."
        )
    else:
        steer_verdict = (
            f"Limited or noisy steerability at 2s beyond random control "
            f"({_fmt_ci(steer2_neg, 'real_minus_rand')})."
        )

    return {
        "association": assoc_verdict,
        "ablation": ablation_verdict,
        "steerability": steer_verdict,
    }


def _build_markdown(
    frozen: dict[str, Any],
    candidates: dict[str, Any],
    summary: dict[str, Any],
    env_log: dict[str, Any],
) -> str:
    vers = env_log.get("versions", {})
    lines: list[str] = []

    # Page 1
    lines.append("# SAE Feature Investigation in GPT-2 Small (`blocks.8.hook_resid_pre`)")
    lines.append("")
    lines.append(
        f"**Model:** `{frozen['model_name']}` | **SAE:** `{frozen['sae_release']}` (`{frozen['sae_id']}`) | "
        f"**Versions:** Python {env_log.get('python_version')}, torch {vers.get('torch')}, "
        f"transformer-lens {vers.get('transformer-lens')}, sae-lens {vers.get('sae-lens')} | "
        f"**Compute:** `{env_log.get('device')}` ({env_log.get('cpu_threads')} threads), "
        f"peak RSS {env_log.get('peak_rss_mb')} MB, runtime {env_log.get('runtime_seconds')} s."
    )
    lines.append("")
    lines.append("## 1. Hypotheses, Feature Selection & Dev Diagnostics (Page 1)")
    lines.append("")
    lines.append("| Feature | Latent ID | Pos Rule | Frozen `s` / `2s` | Hypothesis A (Semantic) vs. B (Lexical) & Test B Prediction |")
    lines.append("| :--- | :---: | :---: | :---: | :--- |")
    for feat in FEATURE_NAMES:
        fc = frozen["features"][feat]
        hyp = fc["hypotheses"]
        lines.append(
            f"| `{feat}` | `{fc['latent_id']}` | `{fc['position_rule']}` | "
            f"`{fc['steering_s']:.3f}` / `{fc['steering_2s']:.3f}` | "
            f"**A:** {hyp['hypothesis_A_semantic']} **B:** {hyp['hypothesis_B_lexical']} "
            f"**Pred:** {hyp['test_family_B_prediction']} |"
        )
    lines.append("")
    lines.append("### Selected Dev Examples & Confound Screening")
    lines.append("")
    lines.append("| Feature | Type | Prompt ID | Family / Confound | Act | Text (truncated) |")
    lines.append("| :--- | :--- | :--- | :--- | :---: | :--- |")
    for feat in FEATURE_NAMES:
        fcan = candidates["features"][feat]
        for ex in fcan["strong_active_dev_examples"][:3]:
            lines.append(
                f"| `{feat}` | Strong Dev | `{ex['prompt_id']}` | `{ex['family']}` | "
                f"{ex['activation']:.3f} | {ex['text'][:75]}... |"
            )
        for ex in fcan["weak_or_zero_dev_examples"][:3]:
            lines.append(
                f"| `{feat}` | Weak/Zero Dev | `{ex['prompt_id']}` | `{ex['family']}` | "
                f"{ex['activation']:.3f} | {ex['text'][:75]}... |"
            )
    lines.append("")
    lines.append("### Dev Confound Analysis (Same Meaning/Different Wording vs. Similar Wording/Different Meaning)")
    lines.append("")
    lines.append("| Feature | Dev Pos Mean | Dev Neg Mean | Semantic-No-Cue Mean | Cue-Without-Meaning Mean | Confound Selectivity | Zero-Act Pos Dev |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for feat in FEATURE_NAMES:
        fcan = candidates["features"][feat]
        st = fcan["selected_latent_stats"]
        zpos = fcan.get("zero_activation_positive_dev_count", 0)
        lines.append(
            f"| `{feat}` | {st['mu_pos']:.3f} | {st['mu_neg']:.3f} | "
            f"{st['mu_confound_semantic_no_cue']:.3f} | {st['mu_confound_cue_without_meaning']:.3f} | "
            f"{st['confound_selectivity']:+.3f} | {zpos}/14 |"
        )

    # Page 2
    lines.append("")
    lines.append("---")
    lines.append("## 2. Dataset Protocol & Causal Intervention Method (Page 2)")
    lines.append("")
    lines.append(
        "Each feature uses **58 prompts** (<=64 tokens, verified single-token target/contrast IDs, "
        "identical trailing token at `position = -1` across matched pairs): **10 Dev pairs** (20 prompts), "
        "**8 Dev Confound prompts** (4 semantic-no-cue, 4 cue-without-meaning; strictly disjoint from Test Family B), "
        "**5 Test Family A pairs** (10 prompts, familiar cue structure on unseen entities), **5 Test Family B pairs** "
        "(10 prompts, unseen lexical/historical constructions with zero reserved Dev cues), and **10 shared Unrelated prompts**. "
        "All candidate selection and steering calibration were frozen in `config/frozen_config.json` "
        f"(SHA-256 `{frozen['sha256'][:12]}...`) prior to evaluating Test A/B."
    )
    lines.append("")
    lines.append(
        "At `blocks.8.hook_resid_pre` position `p = -1`, interventions preserve reconstruction error "
        "$e = h - \\hat{h}$: **Ablation** $h' = h - f_j(h)d_j$, **Steering** $h' = h + s d_j$ and "
        "$h' = h + 2s d_j$, **No-change check** ($\\max|\\Delta\\text{logits}| < 10^{-5}$), and **Matched Random Controls** "
        "(`seed in {0,1,2}`) matching exact $\\ell_2$ norm $\\rho$ (omitted when ablation $f_j(h)=0$). "
        "Effects $\\Delta\\text{score} = \\text{score}_c - \\text{score}_{\\text{base}}$ use intact-pair percentile bootstrap "
        "($B=5000$, seed `42`), and unrelated damage uses $\\text{KL}(P_{\\text{base}}\\|P_c)$ and top-1 flips."
    )
    lines.append("")
    lines.append("![SAE Latent Activations Across Splits](../outputs/figures/fig1_activations.png)")

    # Page 3
    lines.append("")
    lines.append("---")
    lines.append("## 3. Quantitative Causal Results (Page 3)")
    lines.append("")
    lines.append("Raw row-level outputs reside in `outputs/combined_results.csv` and `outputs/combined_results.json`.")
    lines.append("")
    lines.append("### Held-Out Baseline Continuation Preferences")
    lines.append("")
    lines.append("| Feature | Family | Pos Mean Diff (% Expected) | Neg Mean Diff (% Expected) |")
    lines.append("| :--- | :--- | :---: | :---: |")
    for feat in FEATURE_NAMES:
        prefs = summary["features"][feat]["baseline_preferences"]
        fams = ("test_A_explicit_not", "test_B_lexical_never") if feat == "negation_polarity" else ("test_A_tense_cues", "test_B_historical_irregular")
        for fam in fams:
            pp = _find_base_pref(prefs, fam, "positive")
            np_ = _find_base_pref(prefs, fam, "negative")
            lines.append(
                f"| `{feat}` | `{fam}` | {pp['mean_logit_diff']:+.3f} ({pp['pct_expected_sign']:.0f}%) | "
                f"{np_['mean_logit_diff']:+.3f} ({np_['pct_expected_sign']:.0f}%) |"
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
    lines.append("### Unrelated Collateral Damage Summary (Denominator = All 10 Unrelated Prompts)")
    lines.append("")
    lines.append("| Feature | Cond | Real KL Mean | Rand KL Mean | Real Top-1 Flip | Rand Top-1 Flip |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: |")
    for feat in FEATURE_NAMES:
        unrel = summary["features"][feat]["unrelated_collateral_damage"]
        for cond in ("ablation", "steer_s", "steer_2s"):
            u = unrel[cond]
            lines.append(
                f"| `{feat}` | `{cond}` | {u['kl_mean']:.4f} | {u['rand_kl_mean']:.4f} | "
                f"{u['top1_flip_rate']*100:.1f}% | {u['rand_top1_flip_rate']*100:.1f}% |"
            )
    lines.append("")
    lines.append("![Negation Interventions](../outputs/figures/fig2_interventions_negation.png)")
    lines.append("![Tense Interventions](../outputs/figures/fig3_interventions_tense.png)")
    lines.append("![Unrelated KL & Flips](../outputs/figures/fig4_unrelated_kl.png)")

    # Page 4
    lines.append("")
    lines.append("---")
    lines.append("## 4. Counterexamples, Interpretation & Limitations (Page 4)")
    lines.append("")
    for feat in FEATURE_NAMES:
        fsum = summary["features"][feat]
        verdict = _derive_scientific_verdict(feat, fsum)
        ic = fsum["inactive_and_counterexamples"]
        lines.append(f"### `{feat}` (Latent `{fsum['latent_id']}`)")
        lines.append(f"- **Association:** {verdict['association']}")
        lines.append(f"- **Steerability:** {verdict['steerability']}")
        lines.append(f"- **Normal Causal Use (Ablation):** {verdict['ablation']}")
        lines.append(
            f"- **Inactive & Counterexample Audit:** {ic['inactive_positive_test_count']}/{ic['inactive_positive_test_total']} "
            f"held-out positive prompts had zero activation; {ic['baseline_failure_count']} held-out prompts failed baseline preference."
        )
        for ex in ic["inactive_positive_examples"][:1]:
            lines.append(f"  - *Inactive positive example (`{ex['prompt_id']}`):* act={ex['activation']}, base_diff={ex['baseline_logit_diff']} — `{ex['text']}`")
        for ex in ic["ablation_positive_counterexamples"][:1]:
            lines.append(f"  - *Ablation counterexample (`{ex['prompt_id']}`):* act={ex['activation']}, delta={ex['delta_logit_diff']} — `{ex['text']}`")
        lines.append("")

    lines.append("### Scientific Limitations")
    lines.append(
        "- **Inactive & null cases do not prove concept absence:** Zero activation or weak ablation at a single SAE latent only bounds what that latent captures at `blocks.8.hook_resid_pre` (`-1`); the concept may live across other layers, split sibling latents, or the SAE reconstruction error $h - \\hat{h}$.\n"
        "- **Statistical power:** $N=5$ pairs per held-out family yields wide bootstrap confidence intervals.\n"
        "- **Model capacity:** GPT-2 Small (124M) exhibits baseline errors on complex phrasing, bounding how strongly ablation can degrade already modest preferences."
    )

    # Page 5 (References)
    lines.append("")
    lines.append("---")
    lines.append("## References (Page 5 — Additional)")
    lines.append("")
    lines.append("1. Elhage et al. (2022). *Toy Models of Superposition*. Transformer Circuits Thread.")
    lines.append("2. Cunningham et al. (2023). *Sparse Autoencoders Find Highly Interpretable Features in Language Models*. arXiv:2309.08600.")
    lines.append("3. Templeton et al. (2024). *Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet*. Transformer Circuits Thread.")
    lines.append("4. Gao et al. (2024). *Scaling and Evaluating Sparse Autoencoders*. arXiv:2406.04093.")
    lines.append("5. Nanda & Bloom (2022). *TransformerLens*; Bloom (2024). *SAELens* (`gpt2-small-res-jb`).")
    lines.append("")
    return "\n".join(lines)


def _render_pdf_reportlab(
    pdf_path: Path,
    frozen: dict[str, Any],
    candidates: dict[str, Any],
    summary: dict[str, Any],
    env_log: dict[str, Any],
    figures_dir: Path,
) -> int:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    page_tracker: dict[str, int] = {"pages": 0, "refs_page": 0}

    class _TrackedDoc(SimpleDocTemplate):
        def afterFlowable(self, flowable: Any) -> None:
            if isinstance(flowable, Paragraph) and "References (Additional Page)" in flowable.getPlainText():
                page_tracker["refs_page"] = self.page

        def handle_pageEnd(self) -> None:
            page_tracker["pages"] = max(page_tracker["pages"], self.page)
            super().handle_pageEnd()

    doc = _TrackedDoc(
        str(pdf_path),
        pagesize=letter,
        leftMargin=0.45 * inch,
        rightMargin=0.45 * inch,
        topMargin=0.38 * inch,
        bottomMargin=0.38 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleSm", parent=styles["Heading1"], fontSize=12.5, spaceAfter=3)
    h2_style = ParagraphStyle("H2Sm", parent=styles["Heading2"], fontSize=10.0, spaceBefore=3, spaceAfter=2)
    body_style = ParagraphStyle("BodySm", parent=styles["Normal"], fontSize=7.9, leading=9.7, spaceAfter=2.5)
    cell_style = ParagraphStyle("CellSm", parent=styles["Normal"], fontSize=6.7, leading=8.0)

    def _tbl(data: list[list[Any]], col_widths: list[float]) -> Table:
        wrapped = [[Paragraph(str(c), cell_style) for c in row] for row in data]
        t = Table(wrapped, colWidths=col_widths, repeatRows=1)
        t.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EEF5")),
                    ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CCCCCC")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 2.5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 2.5),
                    ("TOPPADDING", (0, 0), (-1, -1), 1.5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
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
            f"<b>Model:</b> {frozen['model_name']} | <b>SAE:</b> {frozen['sae_release']} ({frozen['sae_id']}) | "
            f"<b>Env:</b> Python {env_log.get('python_version')}, torch {vers.get('torch')}, "
            f"TL {vers.get('transformer-lens')}, SAELens {vers.get('sae-lens')} | "
            f"<b>Compute:</b> {env_log.get('device')} ({env_log.get('cpu_threads')} threads), "
            f"peak RSS {env_log.get('peak_rss_mb')} MB, runtime {env_log.get('runtime_seconds')} s.",
            body_style,
        )
    )
    story.append(Paragraph("1. Hypotheses, Feature Selection & Dev Diagnostics", h2_style))
    feat_rows = [["Feature", "Latent", "Pos", "Frozen s / 2s", "Competing Hypotheses & Test Family B Prediction"]]
    for feat in FEATURE_NAMES:
        fc = frozen["features"][feat]
        hyp = fc["hypotheses"]
        feat_rows.append(
            [
                feat,
                fc["latent_id"],
                fc["position_rule"],
                f"{fc['steering_s']:.3f} / {fc['steering_2s']:.3f}",
                f"<b>A:</b> {hyp['hypothesis_A_semantic']}<br/><b>B:</b> {hyp['hypothesis_B_lexical']}<br/>"
                f"<b>Pred:</b> {hyp['test_family_B_prediction']}",
            ]
        )
    story.append(_tbl(feat_rows, [1.0 * inch, 0.45 * inch, 0.55 * inch, 0.85 * inch, 4.75 * inch]))
    story.append(Spacer(1, 3))

    ex_rows = [["Feature", "Bucket", "Prompt ID", "Family", "Act", "Prompt Text"]]
    for feat in FEATURE_NAMES:
        fcan = candidates["features"][feat]
        for ex in fcan["strong_active_dev_examples"][:3]:
            ex_rows.append([feat, "Strong", ex["prompt_id"], ex["family"], f"{ex['activation']:.3f}", ex["text"][:76]])
        for ex in fcan["weak_or_zero_dev_examples"][:3]:
            ex_rows.append([feat, "Weak/0", ex["prompt_id"], ex["family"], f"{ex['activation']:.3f}", ex["text"][:76]])
    story.append(_tbl(ex_rows, [0.95 * inch, 0.5 * inch, 0.9 * inch, 0.95 * inch, 0.45 * inch, 3.85 * inch]))
    story.append(Spacer(1, 3))

    conf_rows = [["Feature", "Dev Pos Mean", "Dev Neg Mean", "Semantic-No-Cue", "Cue-No-Meaning", "Selectivity", "Zero Pos Dev"]]
    for feat in FEATURE_NAMES:
        fcan = candidates["features"][feat]
        st = fcan["selected_latent_stats"]
        zpos = fcan.get("zero_activation_positive_dev_count", 0)
        conf_rows.append(
            [
                feat,
                f"{st['mu_pos']:.3f}",
                f"{st['mu_neg']:.3f}",
                f"{st['mu_confound_semantic_no_cue']:.3f}",
                f"{st['mu_confound_cue_without_meaning']:.3f}",
                f"{st['confound_selectivity']:+.3f}",
                f"{zpos}/14",
            ]
        )
    story.append(_tbl(conf_rows, [1.2 * inch, 0.95 * inch, 0.95 * inch, 1.15 * inch, 1.15 * inch, 1.1 * inch, 1.1 * inch]))

    # --- PAGE 2 ---
    story.append(PageBreak())
    story.append(Paragraph("2. Dataset Protocol & Causal Intervention Method", h2_style))
    story.append(
        Paragraph(
            "Each feature comprises 58 prompts (&le;64 tokens, single-token target/contrast IDs, identical token at "
            "position -1 across matched pairs): 10 Dev pairs (20), 8 Dev Confound prompts (4 semantic-no-cue, "
            "4 cue-without-meaning; strictly disjoint from Test B), 5 Test Family A pairs (10), 5 Test Family B pairs "
            f"(10, zero Dev cue words), and 10 shared Unrelated prompts. Config frozen prior to test runs (SHA-256 {frozen['sha256'][:12]}...).",
            body_style,
        )
    )
    story.append(
        Paragraph(
            "Interventions at blocks.8.hook_resid_pre position -1 preserve reconstruction error e = h - h_hat: "
            "Ablation h' = h - f_j(h) d_j; Steering h' = h + s d_j and h + 2s d_j; No-change verification "
            "(max |delta logits| &lt; 1e-5); and matched random-direction controls (seeds 0,1,2) with identical L2 norm. "
            "Effects use intact-pair bootstrap (B=5000, seed 42); unrelated damage reports forward KL and top-1 flips.",
            body_style,
        )
    )
    fig1 = figures_dir / "fig1_activations.png"
    if fig1.exists():
        story.append(Spacer(1, 6))
        story.append(Image(str(fig1), width=7.4 * inch, height=2.75 * inch))

    # --- PAGE 3 ---
    story.append(PageBreak())
    story.append(Paragraph("3. Quantitative Causal Results", h2_style))
    story.append(
        Paragraph(
            "Full row-level outputs reside in outputs/combined_results.csv and .json. "
            "Baseline preferences (% expected sign) &amp; Unrelated KL / flip summary:",
            body_style,
        )
    )
    base_unrel_rows = [["Feature", "Test A Base (Pos / Neg)", "Test B Base (Pos / Neg)", "Unrel KL (Abl / s / 2s)", "Unrel Rand KL (Abl / s / 2s)", "Flips (2s / Rand)"]]
    for feat in FEATURE_NAMES:
        prefs = summary["features"][feat]["baseline_preferences"]
        fams = ("test_A_explicit_not", "test_B_lexical_never") if feat == "negation_polarity" else ("test_A_tense_cues", "test_B_historical_irregular")
        ap = _find_base_pref(prefs, fams[0], "positive")
        an = _find_base_pref(prefs, fams[0], "negative")
        bp = _find_base_pref(prefs, fams[1], "positive")
        bn = _find_base_pref(prefs, fams[1], "negative")
        u = summary["features"][feat]["unrelated_collateral_damage"]
        base_unrel_rows.append(
            [
                feat,
                f"{ap['mean_logit_diff']:+.2f} ({ap['pct_expected_sign']:.0f}%) / {an['mean_logit_diff']:+.2f} ({an['pct_expected_sign']:.0f}%)",
                f"{bp['mean_logit_diff']:+.2f} ({bp['pct_expected_sign']:.0f}%) / {bn['mean_logit_diff']:+.2f} ({bn['pct_expected_sign']:.0f}%)",
                f"{u['ablation']['kl_mean']:.4f} / {u['steer_s']['kl_mean']:.4f} / {u['steer_2s']['kl_mean']:.4f}",
                f"{u['ablation']['rand_kl_mean']:.4f} / {u['steer_s']['rand_kl_mean']:.4f} / {u['steer_2s']['rand_kl_mean']:.4f}",
                f"{u['steer_2s']['top1_flip_rate']*100:.0f}% / {u['steer_2s']['rand_top1_flip_rate']*100:.0f}%",
            ]
        )
    story.append(_tbl(base_unrel_rows, [0.95 * inch, 1.45 * inch, 1.45 * inch, 1.35 * inch, 1.4 * inch, 1.0 * inch]))
    story.append(Spacer(1, 3))

    res_rows = [["Feature", "Family", "Cond", "Pos (Real)", "Neg (Real)", "Neg (Real - Rand)"]]
    for feat in FEATURE_NAMES:
        by_fam = summary["features"][feat]["intervention_effects"]["by_family"]
        for fam, fam_dict in by_fam.items():
            for cond in ("ablation", "steer_s", "steer_2s"):
                p_b = fam_dict[cond]["positive"]
                n_b = fam_dict[cond]["negative"]
                res_rows.append(
                    [feat, fam, cond, _fmt_ci(p_b, "real"), _fmt_ci(n_b, "real"), _fmt_ci(n_b, "real_minus_rand")]
                )
    story.append(_tbl(res_rows, [1.05 * inch, 1.35 * inch, 0.65 * inch, 1.5 * inch, 1.5 * inch, 1.55 * inch]))
    story.append(Spacer(1, 3))

    fig2 = figures_dir / "fig2_interventions_negation.png"
    fig3 = figures_dir / "fig3_interventions_tense.png"
    fig4 = figures_dir / "fig4_unrelated_kl.png"
    if fig2.exists() and fig3.exists():
        t_imgs = Table(
            [[Image(str(fig2), width=3.65 * inch, height=1.85 * inch), Image(str(fig3), width=3.65 * inch, height=1.85 * inch)]],
            colWidths=[3.8 * inch, 3.8 * inch],
        )
        story.append(t_imgs)
    if fig4.exists():
        story.append(Spacer(1, 2))
        story.append(Image(str(fig4), width=6.5 * inch, height=1.80 * inch))

    # --- PAGE 4 ---
    story.append(PageBreak())
    story.append(Paragraph("4. Counterexamples, Interpretation & Limitations", h2_style))
    for feat in FEATURE_NAMES:
        fsum = summary["features"][feat]
        verdict = _derive_scientific_verdict(feat, fsum)
        ic = fsum["inactive_and_counterexamples"]
        story.append(Paragraph(f"<b>{feat} (Latent {fsum['latent_id']})</b>", body_style))
        story.append(Paragraph(f"&bull; <b>Association:</b> {verdict['association']}", body_style))
        story.append(Paragraph(f"&bull; <b>Steerability:</b> {verdict['steerability']}", body_style))
        story.append(Paragraph(f"&bull; <b>Normal Causal Use:</b> {verdict['ablation']}", body_style))
        story.append(
            Paragraph(
                f"&bull; <b>Audit:</b> {ic['inactive_positive_test_count']}/{ic['inactive_positive_test_total']} "
                f"positive test prompts inactive; {ic['baseline_failure_count']} baseline sign failures.",
                body_style,
            )
        )
        for ex in ic["inactive_positive_examples"][:1]:
            story.append(
                Paragraph(
                    f"&nbsp;&nbsp;<i>Inactive positive ({ex['prompt_id']}):</i> act={ex['activation']} — {ex['text'][:95]}",
                    body_style,
                )
            )
        for ex in ic["ablation_positive_counterexamples"][:1]:
            story.append(
                Paragraph(
                    f"&nbsp;&nbsp;<i>Ablation counterexample ({ex['prompt_id']}):</i> delta={ex['delta_logit_diff']} — {ex['text'][:95]}",
                    body_style,
                )
            )
        story.append(Spacer(1, 4))

    story.append(Paragraph("<b>Limitations</b>", body_style))
    story.append(
        Paragraph(
            "&bull; <b>Inactive cases &amp; null effects do not prove concept absence:</b> Zero activation or weak ablation at a single latent only bounds that latent at blocks.8.hook_resid_pre (-1); the concept may reside in other layers, sibling latents, or reconstruction error h - h_hat.<br/>"
            "&bull; Small test sample size (N=5 pairs per held-out family) produces wide bootstrap intervals.<br/>"
            "&bull; GPT-2 Small (124M) exhibits baseline errors on complex phrasing, bounding measurable ablation drops.",
            body_style,
        )
    )

    # --- PAGE 5 (References) ---
    story.append(PageBreak())
    story.append(Paragraph("References (Additional Page)", h2_style))
    refs = [
        "1. Elhage et al. (2022). Toy Models of Superposition. Transformer Circuits Thread.",
        "2. Cunningham et al. (2023). Sparse Autoencoders Find Highly Interpretable Features in Language Models. arXiv:2309.08600.",
        "3. Templeton et al. (2024). Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet. Transformer Circuits Thread.",
        "4. Gao et al. (2024). Scaling and Evaluating Sparse Autoencoders. arXiv:2406.04093.",
        "5. Nanda & Bloom (2022). TransformerLens; Bloom (2024). SAELens (gpt2-small-res-jb).",
    ]
    for r in refs:
        story.append(Paragraph(r, body_style))

    doc.build(story)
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
) -> dict[str, Any]:
    """Generate report.md and report.pdf directly from saved JSON artifacts."""
    frozen = load_json(frozen_path)
    candidates = load_json(candidate_path)
    summary = load_json(summary_path)
    env_log = load_json(env_path)

    md_text = _build_markdown(frozen, candidates, summary, env_log)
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
