"""Shared utilities for model/SAE loading, batching, seeding, and resource logging."""

from __future__ import annotations

import gc
import importlib.metadata
import json
import os
import platform
import time
import tracemalloc
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch


HOOK_NAME = "blocks.8.hook_resid_pre"
MODEL_NAME = "gpt2-small"
SAE_RELEASE = "gpt2-small-res-jb"
SAE_ID = "blocks.8.hook_resid_pre"
MAX_PROMPT_TOKENS = 64


def _safe_pkg_version(dist_name: str) -> str:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def get_environment_metadata(device: str) -> dict[str, Any]:
    """Collect Python, PyTorch, TransformerLens, SAELens, and hardware details."""
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "device": device,
        "cpu_threads": int(torch.get_num_threads()),
        "cpu_count": os.cpu_count(),
        "versions": {
            "torch": torch.__version__,
            "transformer-lens": _safe_pkg_version("transformer-lens"),
            "sae-lens": _safe_pkg_version("sae-lens"),
            "numpy": _safe_pkg_version("numpy"),
            "pandas": _safe_pkg_version("pandas"),
            "matplotlib": _safe_pkg_version("matplotlib"),
            "psutil": _safe_pkg_version("psutil"),
            "reportlab": _safe_pkg_version("reportlab"),
        },
    }


def _read_proc_peak_rss_mb() -> float | None:
    """Fallback Linux peak RSS reader via /proc/self/status VmHWM."""
    status_path = Path("/proc/self/status")
    if not status_path.exists():
        return None
    try:
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                kb = float(line.split()[1])
                return kb / 1024.0
    except Exception:
        return None
    return None


class ResourceTracker:
    """Tracks wall-clock runtime, tracemalloc peak, and RSS peak memory."""

    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self.start_time: float | None = None
        self.peak_rss_mb: float = 0.0
        self._psutil_proc = None
        try:
            import psutil

            self._psutil_proc = psutil.Process(os.getpid())
        except Exception:
            self._psutil_proc = None

    def start(self) -> None:
        tracemalloc.start()
        self.start_time = time.perf_counter()
        self.sample()

    def sample(self) -> None:
        if self._psutil_proc is not None:
            rss_mb = self._psutil_proc.memory_info().rss / (1024.0 * 1024.0)
            self.peak_rss_mb = max(self.peak_rss_mb, rss_mb)
        proc_hwm = _read_proc_peak_rss_mb()
        if proc_hwm is not None:
            self.peak_rss_mb = max(self.peak_rss_mb, proc_hwm)

    def stop(self) -> dict[str, Any]:
        self.sample()
        elapsed = time.perf_counter() - (self.start_time or time.perf_counter())
        _, peak_traced_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        meta = get_environment_metadata(self.device)
        meta["runtime_seconds"] = round(elapsed, 3)
        meta["peak_tracemalloc_mb"] = round(peak_traced_bytes / (1024.0 * 1024.0), 3)
        meta["peak_rss_mb"] = round(self.peak_rss_mb, 3)
        return meta


def load_model_and_sae(device: str = "cpu") -> tuple[Any, Any]:
    """Load frozen GPT-2 Small and SAELens pretrained SAE (v5 and v6+ compatible)."""
    from sae_lens import SAE  # type: ignore[import-not-found]
    from transformer_lens import HookedTransformer  # type: ignore[import-not-found]

    torch.set_grad_enabled(False)
    model = HookedTransformer.from_pretrained(MODEL_NAME, device=device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    loaded = SAE.from_pretrained(
        release=SAE_RELEASE,
        sae_id=SAE_ID,
        device=device,
    )
    sae = loaded[0] if isinstance(loaded, tuple) else loaded
    sae.eval()
    for param in sae.parameters():
        param.requires_grad_(False)
    return model, sae


def get_sae_decoder_dir(sae: Any, latent_id: int) -> torch.Tensor:
    """Return detached decoder vector d_j in R^{d_model} for latent_id."""
    return sae.W_dec[latent_id].detach()


def encode_sae(sae: Any, h: torch.Tensor) -> torch.Tensor:
    """Encode residual activation h -> latent coefficients f(h) >= 0."""
    with torch.no_grad():
        return sae.encode(h)


def tokenize_single_prompt(model: Any, text: str) -> torch.Tensor:
    """Tokenize one prompt with BOS and assert length <= MAX_PROMPT_TOKENS."""
    tokens = model.to_tokens(text, prepend_bos=True)
    if tokens.ndim != 2 or tokens.shape[0] != 1:
        raise ValueError(f"Expected shape (1, seq_len), got {tuple(tokens.shape)}")
    seq_len = int(tokens.shape[1])
    if seq_len > MAX_PROMPT_TOKENS:
        raise AssertionError(
            f"Prompt exceeds {MAX_PROMPT_TOKENS} tokens ({seq_len}): {text!r}"
        )
    return tokens[0]


def verify_single_token_id(model: Any, token_str: str) -> int:
    """Verify token_str maps to strictly 1 GPT-2 token and return its integer ID."""
    toks = model.to_tokens(token_str, prepend_bos=False)
    if toks.ndim != 2 or toks.shape[0] != 1 or toks.shape[1] != 1:
        raise AssertionError(
            f"Token {token_str!r} must be strictly 1 token, got shape {tuple(toks.shape)}"
        )
    return int(toks[0, 0].item())


def tokenize_batch(model: Any, texts: Sequence[str], device: str) -> tuple[torch.Tensor, list[int]]:
    """Right-pad a batch of prompts and return (tokens[B, T], last_token_indices).

    Right-padding preserves GPT-2 absolute positional embeddings on 0..L_i-1 and
    prevents future padding tokens from affecting causal attention at L_i-1.
    """
    seqs = [tokenize_single_prompt(model, t) for t in texts]
    last_indices = [int(s.shape[0]) - 1 for s in seqs]
    max_len = max(int(s.shape[0]) for s in seqs)

    pad_id = 0
    tokenizer = getattr(model, "tokenizer", None)
    if tokenizer is not None and getattr(tokenizer, "eos_token_id", None) is not None:
        pad_id = int(tokenizer.eos_token_id)

    batch = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        batch[i, : s.shape[0]] = s.to(device)
    return batch, last_indices


def batch_iter(items: Sequence[Any], batch_size: int) -> Iterable[Sequence[Any]]:
    """Yield slices of size <= batch_size."""
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def cleanup_memory() -> None:
    """Release temporary tensors cleanly on memory-constrained CPU runs."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def save_json(path: str | Path, payload: Any) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))
