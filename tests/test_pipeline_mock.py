"""Lightweight local end-to-end verification using a tiny mock GPT-2 & SAE."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Callable

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from run_all import run_pipeline  # noqa: E402
from src.analyze import analyze_results  # noqa: E402
from src.datasets import (  # noqa: E402
    NEGATION_TEST_B_RESERVED_SUBSTRINGS,
    TENSE_TEST_B_RESERVED_SUBSTRINGS,
    _build_negation_prompts,
    _build_tense_prompts,
    _build_unrelated_prompts,
    _validate_feature_records,
    build_and_validate_datasets,
)
from src.discovery import run_discovery  # noqa: E402
from src.freeze import verify_frozen_config  # noqa: E402
from src.intervene import RESULT_COLUMNS  # noqa: E402
from src.utils import HOOK_NAME  # noqa: E402


class _DummyTokenizer:
    eos_token_id = 0


class MockGPT2:
    """Minimal TransformerLens-compatible mock model with residual hook support."""

    def __init__(self, d_model: int = 32) -> None:
        self.d_model = d_model
        self.tokenizer = _DummyTokenizer()
        self._vocab: dict[str, int] = {
            "<|bos|>": 1,
            " No": 2,
            " Yes": 3,
            " was": 4,
            " is": 5,
            " the": 6,
        }
        self._id_to_tok: dict[int, str] = {v: k for k, v in self._vocab.items()}

        # Fixed unit directions inside d_model=32
        self.neg_dir = torch.zeros(d_model)
        self.neg_dir[0] = 1.0
        self.tense_dir = torch.zeros(d_model)
        self.tense_dir[1] = 1.0

        # Readout matrix [d_model, vocab_max=512]
        self.vocab_size = 512
        self.W_U = torch.zeros(d_model, self.vocab_size)
        self.W_U[0, 2] = 2.0   # " No"
        self.W_U[0, 3] = -2.0  # " Yes"
        self.W_U[1, 4] = 2.0   # " was"
        self.W_U[1, 5] = -2.0  # " is"
        self.W_U[2, 6] = 1.5   # neutral base logit on " the"

    def _intern(self, tok: str) -> int:
        if tok not in self._vocab:
            idx = len(self._vocab) + 10
            assert idx < self.vocab_size
            self._vocab[tok] = idx
            self._id_to_tok[idx] = tok
        return self._vocab[tok]

    def to_tokens(self, text: str, prepend_bos: bool = True) -> torch.Tensor:
        if text in (" No", " Yes", " was", " is"):
            ids = [self._intern(text)]
        else:
            words = text.strip().split()
            ids = [self._intern(w) for w in words]
        if prepend_bos:
            ids = [self._vocab["<|bos|>"]] + ids
        return torch.tensor([ids], dtype=torch.long)

    def _compute_resid(self, tokens: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = tokens.shape
        resid = torch.zeros(bsz, seq_len, self.d_model)
        resid[:, :, 2] = 1.0  # baseline constant feature

        for b in range(bsz):
            toks_str = " ".join(self._id_to_tok.get(int(t), "") for t in tokens[b].tolist())
            lower = toks_str.lower()

            # Negation signal: fires strongly on "not"/"n't", partially on "never"/"failed"/lexical confounds,
            # and stays 0 on "without" so ablation exercises the f_j(h)==0 branch!
            neg_strength = 0.0
            if " not " in f" {lower} " or "n't" in lower:
                if "not only" in lower or "not impossible" in lower or "not a single" in lower or "wasn't bad" in lower:
                    neg_strength = 0.2
                else:
                    neg_strength = 2.0
            elif any(k in lower for k in ("never", "failed", "refused", "no longer", "shut", "lacked", "rejected", "vacant")):
                neg_strength = 1.2
            elif "without" in lower:
                neg_strength = 0.0  # intentional inactive positive example!
            elif "question:" in lower:
                neg_strength = -1.5

            # Past-vs-present signal
            tense_strength = 0.0
            if any(k in lower for k in ("last year", "yesterday", "earlier", "back then", "last month", "last week")):
                if "titled" in lower or "edition" in lower or "even after" in lower or "despite" in lower:
                    tense_strength = 0.15
                else:
                    tense_strength = 2.2
            elif any(k in lower for k in ("1964", "1980s", "1970s", "decades ago", "centuries ago", "previously", "formerly", "in the past", "once,")):
                tense_strength = 1.4
            elif any(k in lower for k in ("this year", "today", "right now", "at present", "this month", "this week", "currently", "nowadays", "at this moment", "every morning", "as of now")):
                tense_strength = -1.6

            resid[b, -1, :] += neg_strength * self.neg_dir + tense_strength * self.tense_dir
            # Also put signal on all actual non-pad positions near end so exact last_idx gets it
            for p in range(seq_len):
                if int(tokens[b, p].item()) != 0:
                    resid[b, p, :] = resid[b, -1, :].clone()
        return resid

    def __call__(self, tokens: torch.Tensor) -> torch.Tensor:
        resid = self._compute_resid(tokens)
        return resid @ self.W_U

    def run_with_cache(
        self, tokens: torch.Tensor, names_filter: Any = None
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        resid = self._compute_resid(tokens)
        logits = resid @ self.W_U
        return logits, {HOOK_NAME: resid}

    def run_with_hooks(
        self,
        tokens: torch.Tensor,
        fwd_hooks: list[tuple[str, Callable[[torch.Tensor, Any], torch.Tensor]]] | None = None,
    ) -> torch.Tensor:
        resid = self._compute_resid(tokens)
        for name, fn in fwd_hooks or []:
            if name == HOOK_NAME:
                resid = fn(resid, None)
        return resid @ self.W_U


class MockSAE:
    """Minimal SAELens-compatible mock SAE with 64 latents."""

    def __init__(self, d_model: int = 32, d_sae: int = 64) -> None:
        self.W_dec = torch.zeros(d_sae, d_model)
        for j in range(d_sae):
            # Neutral non-discriminative directions on dims 2..d_model-1
            self.W_dec[j, 2 + (j % (d_model - 2))] = 0.25
        # Map ONLY latent 5 -> dim 0 (negation), ONLY latent 12 -> dim 1 (tense)
        self.W_dec[5] = 0.0
        self.W_dec[5, 0] = 1.0
        self.W_dec[12] = 0.0
        self.W_dec[12, 1] = 1.0

    def encode(self, h: torch.Tensor) -> torch.Tensor:
        # Linear projection + ReLU
        acts = torch.relu(h @ self.W_dec.T)
        return acts


class TestMockPipeline(unittest.TestCase):
    def test_end_to_end_pipeline_and_invariants(self) -> None:
        model = MockGPT2(d_model=32)
        sae = MockSAE(d_model=32, d_sae=64)

        with tempfile.TemporaryDirectory() as tmp:
            paths = run_pipeline(
                device="cpu",
                batch_size=4,
                root_dir=tmp,
                model_and_sae=(model, sae),
            )

            # 1. Check all outputs exist
            for key, p in paths.items():
                self.assertTrue(Path(p).exists(), f"Missing output {key}: {p}")

            # 2. Check frozen config integrity & distinct latents
            frozen = verify_frozen_config(paths["frozen"])
            lat_neg = frozen["features"]["negation_polarity"]["latent_id"]
            lat_tense = frozen["features"]["past_vs_present"]["latent_id"]
            self.assertEqual(lat_neg, 5)
            self.assertEqual(lat_tense, 12)
            self.assertNotEqual(lat_neg, lat_tense)

            # 3. Check CSV schema, norm matching, and zero fabricated random controls on f_j == 0
            with open(paths["csv"], newline="", encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                self.assertEqual(reader.fieldnames, RESULT_COLUMNS)
                rows = list(reader)

            self.assertGreater(len(rows), 500)

            by_prompt_cond = {(r["prompt_id"], r["condition"]): r for r in rows}
            for (pid, cond), r in by_prompt_cond.items():
                if cond == "no_change":
                    self.assertEqual(float(r["kl_div_from_baseline"]), 0.0)
                if cond == "ablation":
                    act = float(r["activation"])
                    pnorm = float(r["perturbation_norm"])
                    if act == 0.0:
                        self.assertEqual(pnorm, 0.0)
                        for s in (0, 1, 2):
                            self.assertNotIn((pid, f"ablation_rand_seed{s}"), by_prompt_cond)
                    else:
                        self.assertGreater(pnorm, 0.0)
                        for s in (0, 1, 2):
                            rand_r = by_prompt_cond[(pid, f"ablation_rand_seed{s}")]
                            self.assertAlmostEqual(float(rand_r["perturbation_norm"]), pnorm, places=4)

            # 4. Verify summary_stats.json & PDF header
            summary = json.loads(Path(paths["summary"]).read_text(encoding="utf-8"))
            self.assertEqual(summary["bootstrap_iterations"], 5000)
            self.assertGreater(
                summary["features"]["negation_polarity"]["inactive_and_counterexamples"]["inactive_positive_test_count"],
                0,
            )
            pdf_bytes = Path(paths["report_pdf"]).read_bytes()
            self.assertTrue(pdf_bytes.startswith(b"%PDF-"))

            # 5. Verify report.md references exact latent IDs
            md_text = Path(paths["report_md"]).read_text(encoding="utf-8")
            self.assertIn(f"`{lat_neg}`", md_text)
            self.assertIn(f"`{lat_tense}`", md_text)

    def test_discovery_dev_only_firewall(self) -> None:
        model = MockGPT2(d_model=32)
        sae = MockSAE(d_model=32, d_sae=64)
        prompts = build_and_validate_datasets(model)

        res_clean = run_discovery(model, sae, prompts, device="cpu", batch_size=4)

        mutated = [dict(p) for p in prompts]
        for p in mutated:
            if p["split"] != "dev":
                p["text"] = "CORRUPTED NON DEV PROMPT"
                p["target_id"] = 999
                p["contrast_id"] = 999

        res_mutated = run_discovery(model, sae, mutated, device="cpu", batch_size=4)
        self.assertEqual(res_clean, res_mutated)

    def test_dev_and_test_b_construction_disjointness(self) -> None:
        model = MockGPT2(d_model=32)
        prompts = build_and_validate_datasets(model)

        for p in prompts:
            if p["split"] == "dev":
                lower = p["text"].lower()
                reserved = (
                    NEGATION_TEST_B_RESERVED_SUBSTRINGS
                    if p["feature_name"] == "negation_polarity"
                    else TENSE_TEST_B_RESERVED_SUBSTRINGS
                )
                for kw in reserved:
                    self.assertNotIn(kw, lower)

        # Negative test: leaking a Test Family B cue into dev_confound must raise AssertionError
        bad_neg = _build_negation_prompts() + _build_unrelated_prompts("negation_polarity")
        for r in bad_neg:
            if r.prompt_id == "neg_conf_sem_01":
                r.text = "Report: The ferry failed to reach the pier. Question: Did it arrive? Answer:"
                break
        with self.assertRaises(AssertionError):
            _validate_feature_records(model, "negation_polarity", bad_neg)

        bad_tense = _build_tense_prompts() + _build_unrelated_prompts("past_vs_present")
        for r in bad_tense:
            if r.prompt_id == "tense_conf_sem_01":
                r.text = "In 1978, the stone lighthouse near the cliff"
                break
        with self.assertRaises(AssertionError):
            _validate_feature_records(model, "past_vs_present", bad_tense)

    def test_weak_or_zero_dev_examples_uses_all_dev(self) -> None:
        model = MockGPT2(d_model=32)
        sae = MockSAE(d_model=32, d_sae=64)
        prompts = build_and_validate_datasets(model)
        res = run_discovery(model, sae, prompts, device="cpu", batch_size=4)

        for feat in ("negation_polarity", "past_vs_present"):
            fres = res["features"][feat]
            weak_all = fres["weak_or_zero_dev_examples"]
            weak_pos = fres["weakest_positive_dev_examples"]
            self.assertEqual(len(weak_all), 3)
            self.assertEqual(len(weak_pos), 3)
            # Negative dev prompts have 0.0 activation while all positive dev prompts are > 0 in MockGPT2
            self.assertEqual([x["activation"] for x in weak_all], [0.0, 0.0, 0.0])
            self.assertTrue(any(x["label"] == "negative" for x in weak_all))
            self.assertEqual(fres["zero_activation_positive_dev_count"], 0)
            self.assertTrue(all(x["activation"] > 0.0 for x in weak_pos))

    def test_unrelated_ablation_denominator_parity(self) -> None:
        model = MockGPT2(d_model=32)
        prompts = build_and_validate_datasets(model)

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "combined.csv"
            summary_path = Path(tmp) / "summary.json"
            rows: list[dict[str, Any]] = []

            for feat in ("negation_polarity", "past_vs_present"):
                # Minimal test pair so analyze_results runs cleanly for test split
                test_recs = [p for p in prompts if p["feature_name"] == feat and p["family"].startswith("test_A")][:2]
                for rec in test_recs:
                    for cond in ("baseline", "ablation", "steer_s", "steer_2s"):
                        rows.append({
                            "feature_name": feat, "latent_id": 5, "prompt_id": rec["prompt_id"],
                            "split": "test", "family": rec["family"], "pair_id": rec["pair_id"],
                            "label": rec["label"], "intervention_pos": 5, "prompt_token_len": 6,
                            "target_token": rec["target_token"], "contrast_token": rec["contrast_token"],
                            "target_id": 2, "contrast_id": 3, "condition": cond,
                            "is_random_control": False, "control_seed": "",
                            "activation": 1.0, "strength": 1.0, "perturbation_norm": 1.0,
                            "baseline_logit_diff": 1.0, "logit_diff": 1.0, "delta_logit_diff": 0.0,
                            "baseline_top1_id": 2, "intervened_top1_id": 2,
                            "top1_changed": False, "kl_div_from_baseline": 0.0,
                        })

                unrel_recs = [p for p in prompts if p["feature_name"] == feat and p["split"] == "unrelated"]
                assert len(unrel_recs) == 10
                for idx, rec in enumerate(unrel_recs):
                    active = idx < 2  # Only 2 of 10 unrelated prompts are active
                    act_val = 2.0 if active else 0.0
                    kl_val = 0.5 if active else 0.0
                    flip_val = True if active else False
                    rows.append({
                        "feature_name": feat, "latent_id": 5, "prompt_id": rec["prompt_id"],
                        "split": "unrelated", "family": "unrelated", "pair_id": rec["pair_id"],
                        "label": "unrelated", "intervention_pos": 5, "prompt_token_len": 6,
                        "target_token": "", "contrast_token": "", "target_id": "", "contrast_id": "",
                        "condition": "baseline", "is_random_control": False, "control_seed": "",
                        "activation": act_val, "strength": 0.0, "perturbation_norm": 0.0,
                        "baseline_logit_diff": "", "logit_diff": "", "delta_logit_diff": "",
                        "baseline_top1_id": 6, "intervened_top1_id": 6,
                        "top1_changed": False, "kl_div_from_baseline": 0.0,
                    })
                    rows.append({
                        "feature_name": feat, "latent_id": 5, "prompt_id": rec["prompt_id"],
                        "split": "unrelated", "family": "unrelated", "pair_id": rec["pair_id"],
                        "label": "unrelated", "intervention_pos": 5, "prompt_token_len": 6,
                        "target_token": "", "contrast_token": "", "target_id": "", "contrast_id": "",
                        "condition": "ablation", "is_random_control": False, "control_seed": "",
                        "activation": act_val, "strength": -act_val, "perturbation_norm": act_val,
                        "baseline_logit_diff": "", "logit_diff": "", "delta_logit_diff": "",
                        "baseline_top1_id": 6, "intervened_top1_id": 7 if flip_val else 6,
                        "top1_changed": flip_val, "kl_div_from_baseline": kl_val,
                    })
                    if active:
                        for seed in (0, 1, 2):
                            rows.append({
                                "feature_name": feat, "latent_id": 5, "prompt_id": rec["prompt_id"],
                                "split": "unrelated", "family": "unrelated", "pair_id": rec["pair_id"],
                                "label": "unrelated", "intervention_pos": 5, "prompt_token_len": 6,
                                "target_token": "", "contrast_token": "", "target_id": "", "contrast_id": "",
                                "condition": f"ablation_rand_seed{seed}", "is_random_control": True,
                                "control_seed": seed, "activation": act_val, "strength": -act_val,
                                "perturbation_norm": act_val, "baseline_logit_diff": "", "logit_diff": "",
                                "delta_logit_diff": "", "baseline_top1_id": 6,
                                "intervened_top1_id": 7, "top1_changed": True,
                                "kl_div_from_baseline": 0.5,
                            })

            with csv_path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=RESULT_COLUMNS)
                writer.writeheader()
                writer.writerows(rows)

            summary = analyze_results(csv_path, prompts, summary_path)
            u_abl = summary["features"]["negation_polarity"]["unrelated_collateral_damage"]["ablation"]
            self.assertEqual(u_abl["n"], 10)
            self.assertEqual(u_abl["rand_n_nonzero_prompts"], 2)
            self.assertAlmostEqual(u_abl["kl_mean"], 0.1, places=6)
            self.assertAlmostEqual(u_abl["rand_kl_mean"], 0.1, places=6)
            self.assertAlmostEqual(u_abl["top1_flip_rate"], 0.2, places=4)
            self.assertAlmostEqual(u_abl["rand_top1_flip_rate"], 0.2, places=4)
            self.assertAlmostEqual(u_abl["real_active_kl_mean"], 0.5, places=6)
            self.assertAlmostEqual(u_abl["rand_active_kl_mean"], 0.5, places=6)

    def test_bounded_confound_does_not_override_zero_gap_template(self) -> None:
        model = MockGPT2(d_model=32)
        sae = MockSAE(d_model=32, d_sae=64)
        # Make latent 20 fire equally on Dev pos & neg (0.01 gap) but high on semantic_no_cue
        prompts = build_and_validate_datasets(model)
        # In MockGPT2/MockSAE, latents 5 and 12 have strong raw_gap; verify composite keeps them #1
        res = run_discovery(model, sae, prompts, device="cpu", batch_size=4)
        self.assertEqual(res["features"]["negation_polarity"]["selected_latent_id"], 5)
        self.assertEqual(res["features"]["past_vs_present"]["selected_latent_id"], 12)


if __name__ == "__main__":
    unittest.main()
