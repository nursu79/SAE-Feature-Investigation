"""Single-command end-to-end reproduction pipeline for SAE Feature Investigation."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.analyze import analyze_results
from src.datasets import build_and_validate_datasets
from src.discovery import run_discovery
from src.freeze import freeze_config
from src.intervene import run_interventions
from src.plots import generate_all_plots
from src.report_builder import build_report
from src.utils import ResourceTracker, cleanup_memory, load_model_and_sae, save_json


def run_pipeline(
    device: str = "cpu",
    batch_size: int = 4,
    root_dir: str | Path | None = None,
    model_and_sae: tuple[object, object] | None = None,
) -> dict[str, str]:
    """Execute Phases 1 -> 5 cleanly and return key artifact paths."""
    root = Path(root_dir) if root_dir is not None else Path(__file__).resolve().parent
    outputs_dir = root / "outputs"
    figures_dir = outputs_dir / "figures"
    config_dir = root / "config"
    report_dir = root / "report"
    for d in (outputs_dir, figures_dir, config_dir, report_dir):
        d.mkdir(parents=True, exist_ok=True)

    tracker = ResourceTracker(device=device)
    tracker.start()

    if model_and_sae is None:
        print(f"[Phase 0] Loading frozen gpt2-small + gpt2-small-res-jb on {device}...")
        model, sae = load_model_and_sae(device=device)
    else:
        model, sae = model_and_sae
    tracker.sample()

    prompts_path = outputs_dir / "prompts.json"
    candidate_path = outputs_dir / "candidate_log.json"
    frozen_path = config_dir / "frozen_config.json"
    csv_path = outputs_dir / "combined_results.csv"
    json_path = outputs_dir / "combined_results.json"
    summary_path = outputs_dir / "summary_stats.json"
    env_path = outputs_dir / "environment_log.json"
    report_md_path = report_dir / "report.md"
    report_pdf_path = report_dir / "report.pdf"

    print("[Phase 1] Building and validating datasets...")
    prompts = build_and_validate_datasets(model, output_path=str(prompts_path))
    tracker.sample()

    print("[Phase 2] Running Dev-only candidate discovery & steering calibration...")
    discovery_res = run_discovery(
        model,
        sae,
        prompts,
        device=device,
        batch_size=batch_size,
        output_path=str(candidate_path),
    )
    tracker.sample()

    print("[Phase 2b] Freezing config/frozen_config.json with SHA-256 lock...")
    frozen = freeze_config(discovery_res, prompts, output_path=frozen_path)

    print("[Phase 3] Running causal interventions & matched random controls...")
    rows = run_interventions(
        model,
        sae,
        frozen_config_path=frozen_path,
        all_prompts=prompts,
        device=device,
        batch_size=batch_size,
        csv_path=csv_path,
        json_path=json_path,
    )
    tracker.sample()
    cleanup_memory()

    print("[Phase 4] Computing intact-pair bootstrap CIs, KL metrics & 300-DPI figures...")
    summary = analyze_results(csv_path, prompts, output_path=summary_path)
    fig_paths = generate_all_plots(csv_path, summary_path, prompts, figures_dir=figures_dir)
    tracker.sample()

    env_log = tracker.stop()
    save_json(env_path, env_log)

    print("[Phase 5] Rendering report.md and report.pdf from summary_stats.json...")
    rep_info = build_report(
        frozen_path=frozen_path,
        candidate_path=candidate_path,
        summary_path=summary_path,
        env_path=env_path,
        figures_dir=figures_dir,
        report_md_path=report_md_path,
        report_pdf_path=report_pdf_path,
    )

    print("\n=== Self-Audit Summary ===")
    for feat, fc in frozen["features"].items():
        print(
            f"  - {feat}: latent_id={fc['latent_id']}, s={fc['steering_s']}, "
            f"2s={fc['steering_2s']}, baseline_acc={discovery_res['features'][feat]['dev_baseline_summary']['dev_pair_separation_accuracy']}"
        )
    print(f"  - Total exported rows: {len(rows)}")
    print(f"  - Figures rendered: {len(fig_paths)}")
    print(f"  - Runtime: {env_log['runtime_seconds']}s | Peak RSS: {env_log['peak_rss_mb']} MB")
    print(f"  - Report generated ({rep_info['pdf_engine']}, {rep_info['total_pages']} pages): {rep_info['report_pdf']}")

    return {
        "prompts": str(prompts_path),
        "candidates": str(candidate_path),
        "frozen": str(frozen_path),
        "csv": str(csv_path),
        "json": str(json_path),
        "summary": str(summary_path),
        "env": str(env_path),
        "report_md": rep_info["report_md"],
        "report_pdf": rep_info["report_pdf"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GPT-2 Small SAE Feature Investigation end-to-end.")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="Execution device (default: cpu)")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size for forward passes (default: 4)")
    args = parser.parse_args()
    run_pipeline(device=args.device, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
