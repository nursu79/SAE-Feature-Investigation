"""Generate 300-DPI colorblind-safe publication figures from CSV & summary_stats.json."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.datasets import FEATURE_NAMES
from src.utils import load_json


# Colorblind-safe Okabe-Ito palette
COLOR_POS = "#0072B2"
COLOR_NEG = "#D55E00"
COLOR_UNREL = "#7F7F7F"
COLOR_REAL = "#0072B2"
COLOR_RAND = "#E69F00"

FEATURE_TITLES = {
    "negation_polarity": "Feature 1: Negation & Polarity",
    "past_vs_present": "Feature 2: Past vs. Present",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 300,
        }
    )


def _plot_activations(
    df: pd.DataFrame,
    prompts_lookup: dict[str, dict[str, Any]],
    summary: dict[str, Any],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=False)
    rng = np.random.default_rng(7)

    for ax, feat in zip(axes, FEATURE_NAMES):
        latent_id = summary["features"][feat]["latent_id"]
        sub = df[(df["feature_name"] == feat) & (df["condition"] == "baseline")].copy()
        sub["confound_type"] = sub["prompt_id"].map(
            lambda pid: prompts_lookup.get(pid, {}).get("confound_type", "")
        )

        def _bucket(row: pd.Series) -> str:
            fam = str(row["family"])
            if fam.startswith("dev_explicit") or fam.startswith("dev_tense"):
                return "Dev"
            if fam == "dev_confound":
                return "Conf(Sem)" if row["confound_type"] == "semantic_no_cue" else "Conf(Cue)"
            if fam.startswith("test_A"):
                return "Test A"
            if fam.startswith("test_B"):
                return "Test B"
            return "Unrel"

        sub["bucket"] = sub.apply(_bucket, axis=1)
        buckets = ["Dev", "Conf(Sem)", "Conf(Cue)", "Test A", "Test B", "Unrel"]

        for x_idx, bname in enumerate(buckets):
            bsub = sub[sub["bucket"] == bname]
            for lbl, offset, col in (
                ("positive", -0.16, COLOR_POS),
                ("negative", 0.16, COLOR_NEG),
                ("unrelated", 0.0, COLOR_UNREL),
            ):
                lsub = bsub[bsub["label"] == lbl]
                if len(lsub) == 0:
                    continue
                vals = lsub["activation"].to_numpy(dtype=np.float64)
                x_center = x_idx + (0.0 if bname in ("Conf(Sem)", "Conf(Cue)", "Unrel") else offset)
                jitter = rng.uniform(-0.06, 0.06, size=len(vals))
                ax.scatter(
                    np.full_like(vals, x_center) + jitter,
                    vals,
                    color=col,
                    alpha=0.78,
                    s=24,
                    edgecolors="white",
                    linewidths=0.4,
                    zorder=3,
                )
                mean_v = float(np.mean(vals))
                ax.hlines(
                    mean_v,
                    x_center - 0.12,
                    x_center + 0.12,
                    colors=col,
                    linewidths=2.0,
                    zorder=4,
                )

        ax.axhline(0.0, color="#BBBBBB", linestyle="--", linewidth=0.8, zorder=1)
        ax.set_xticks(range(len(buckets)))
        ax.set_xticklabels(buckets, rotation=20, ha="right")
        ax.set_ylabel("SAE Latent Activation f_j(h)")
        ax.set_title(f"{FEATURE_TITLES[feat]} (Latent {latent_id})")

    # Shared legend
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=COLOR_POS, markersize=6, label="Positive (Negated / Past)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=COLOR_NEG, markersize=6, label="Negative (Affirmative / Present)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=COLOR_UNREL, markersize=6, label="Unrelated"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_feature_interventions(
    summary: dict[str, Any],
    feature_name: str,
    out_path: Path,
) -> None:
    fsum = summary["features"][feature_name]
    latent_id = fsum["latent_id"]
    by_fam = fsum["intervention_effects"]["by_family"]
    families = sorted(by_fam.keys())
    conds = ["ablation", "steer_s", "steer_2s"]
    cond_labels = ["Ablation", "Steer (s)", "Steer (2s)"]

    fig, axes = plt.subplots(2, 2, figsize=(9.8, 6.2), sharex=True, sharey="row")
    for row_idx, fam in enumerate(families):
        for col_idx, lbl in enumerate(("positive", "negative")):
            ax = axes[row_idx, col_idx]
            x = np.arange(len(conds), dtype=np.float64)

            real_m, real_lo, real_hi = [], [], []
            rand_m, rand_lo, rand_hi = [], [], []
            for cond in conds:
                b = by_fam[fam][cond][lbl]
                real_m.append(b["real_mean"])
                real_lo.append(max(0.0, b["real_mean"] - b["real_ci95_lo"]))
                real_hi.append(max(0.0, b["real_ci95_hi"] - b["real_mean"]))
                rand_m.append(b["rand_mean"])
                rand_lo.append(max(0.0, b["rand_mean"] - b["rand_ci95_lo"]))
                rand_hi.append(max(0.0, b["rand_ci95_hi"] - b["rand_mean"]))

            ax.axhline(0.0, color="#888888", linestyle="--", linewidth=0.9)
            ax.errorbar(
                x - 0.12,
                real_m,
                yerr=[real_lo, real_hi],
                fmt="o",
                color=COLOR_REAL,
                ecolor=COLOR_REAL,
                capsize=4,
                markersize=6,
                linewidth=1.5,
                label="Real SAE direction",
            )
            ax.errorbar(
                x + 0.12,
                rand_m,
                yerr=[rand_lo, rand_hi],
                fmt="s",
                color=COLOR_RAND,
                ecolor=COLOR_RAND,
                markerfacecolor="white",
                markeredgewidth=1.5,
                capsize=4,
                markersize=6,
                linewidth=1.5,
                label="Matched random control",
            )
            ax.set_xticks(x)
            ax.set_xticklabels(cond_labels)
            fam_short = fam.replace("test_A_", "Test A: ").replace("test_B_", "Test B: ").replace("_", " ")
            lbl_title = "Positive Prompts" if lbl == "positive" else "Negative Prompts"
            ax.set_title(f"{fam_short} | {lbl_title}")
            if col_idx == 0:
                ax.set_ylabel("Delta Logit Diff (95% CI)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.98))
    fig.suptitle(
        f"{FEATURE_TITLES[feature_name]} (Latent {latent_id}) — Held-Out Causal Interventions",
        y=1.02,
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_unrelated_kl(summary: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    conds = ["ablation", "steer_s", "steer_2s"]
    cond_labels = ["Ablation", "Steer (s)", "Steer (2s)"]
    x = np.arange(len(conds), dtype=np.float64)
    width = 0.18

    for ax, metric_key, rand_key, ylabel, title in (
        (
            axes[0],
            "kl_mean",
            "rand_kl_mean",
            "Mean KL(P_base || P_intervened)",
            "Unrelated Prompts: Mean KL Divergence",
        ),
        (
            axes[1],
            "top1_flip_rate",
            "rand_top1_flip_rate",
            "Top-1 Prediction Flip Rate",
            "Unrelated Prompts: Top-1 Flip Rate",
        ),
    ):
        offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]
        series = [
            ("negation_polarity", metric_key, COLOR_REAL, "-", "Negation (Real)"),
            ("negation_polarity", rand_key, COLOR_RAND, "//", "Negation (Rand)"),
            ("past_vs_present", metric_key, "#009E73", "-", "Tense (Real)"),
            ("past_vs_present", rand_key, "#CC79A7", "//", "Tense (Rand)"),
        ]
        for (feat, key, col, hatch, label), off in zip(series, offsets):
            u = summary["features"][feat]["unrelated_collateral_damage"]
            vals = [float(u[c][key]) for c in conds]
            ax.bar(
                x + off,
                vals,
                width=width,
                color=col,
                hatch=hatch if hatch != "-" else None,
                edgecolor="black",
                linewidth=0.5,
                alpha=0.88,
                label=label,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(cond_labels)
        ax.set_ylabel(ylabel)
        ax.set_title(title)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_all_plots(
    csv_path: str | Path,
    summary_path: str | Path,
    prompts_json: list[dict[str, Any]],
    figures_dir: str | Path,
) -> list[str]:
    """Render all 4 PNG figures and return their file paths."""
    _configure_style()
    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    summary = load_json(summary_path)
    prompts_lookup = {p["prompt_id"]: p for p in prompts_json}

    p1 = fig_dir / "fig1_activations.png"
    p2 = fig_dir / "fig2_interventions_negation.png"
    p3 = fig_dir / "fig3_interventions_tense.png"
    p4 = fig_dir / "fig4_unrelated_kl.png"

    _plot_activations(df, prompts_lookup, summary, p1)
    _plot_feature_interventions(summary, "negation_polarity", p2)
    _plot_feature_interventions(summary, "past_vs_present", p3)
    _plot_unrelated_kl(summary, p4)

    return [str(p1), str(p2), str(p3), str(p4)]
