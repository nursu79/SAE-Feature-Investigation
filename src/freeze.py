"""Config freezing and SHA-256 integrity verification prior to test evaluation."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.datasets import FEATURE_NAMES
from src.utils import HOOK_NAME, MODEL_NAME, SAE_ID, SAE_RELEASE, load_json, save_json


def _canonical_sha256(payload: dict[str, Any]) -> str:
    clean = {k: v for k, v in payload.items() if k != "sha256"}
    raw = json.dumps(clean, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def freeze_config(
    discovery_results: dict[str, Any],
    all_prompts: list[dict[str, Any]],
    output_path: str | Path,
) -> dict[str, Any]:
    """Freeze Dev-discovered latents, steering strengths, and prompt specs."""
    features_cfg: dict[str, Any] = {}
    for feat in FEATURE_NAMES:
        f_res = discovery_results["features"][feat]
        s_val = float(f_res["steering_s"])
        s2_val = round(2.0 * s_val, 4)
        feat_prompts = [r for r in all_prompts if r["feature_name"] == feat]
        features_cfg[feat] = {
            "latent_id": int(f_res["selected_latent_id"]),
            "position_rule": f_res["position_rule"],
            "steering_s": s_val,
            "steering_2s": s2_val,
            "hypotheses": f_res["hypotheses"],
            "prompt_specs": [
                {
                    "prompt_id": r["prompt_id"],
                    "split": r["split"],
                    "family": r["family"],
                    "pair_id": r["pair_id"],
                    "label": r["label"],
                    "target_token": r["target_token"],
                    "contrast_token": r["contrast_token"],
                    "target_id": r["target_id"],
                    "contrast_id": r["contrast_id"],
                    "prompt_token_len": r["prompt_token_len"],
                    "intervention_pos": r["intervention_pos"],
                }
                for r in feat_prompts
            ],
        }

    frozen: dict[str, Any] = {
        "model_name": MODEL_NAME,
        "sae_release": SAE_RELEASE,
        "sae_id": SAE_ID,
        "hook_name": HOOK_NAME,
        "random_seeds": [0, 1, 2],
        "no_change_tolerance": 1e-5,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "features": features_cfg,
    }
    frozen["sha256"] = _canonical_sha256(frozen)
    save_json(output_path, frozen)
    return frozen


def verify_frozen_config(path: str | Path) -> dict[str, Any]:
    """Load frozen_config.json and verify SHA-256 checksum and distinct latents."""
    frozen = load_json(path)
    expected = _canonical_sha256(frozen)
    actual = frozen.get("sha256")
    if actual != expected:
        raise AssertionError(
            f"frozen_config.json checksum mismatch: expected {expected}, got {actual}"
        )
    latent_ids = [frozen["features"][f]["latent_id"] for f in FEATURE_NAMES]
    if len(set(latent_ids)) != len(FEATURE_NAMES):
        raise AssertionError(f"Frozen latents are not distinct: {latent_ids}")
    return frozen
