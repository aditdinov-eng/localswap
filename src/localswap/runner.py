"""Local GGUF inference via llama-cpp-python, plus model download.

Heavy imports (`llama_cpp`, `huggingface_hub`) are done lazily inside functions so the
pure modules and their tests stay importable on a machine without the C++ runtime built.
Everything here is CPU-only by design — this project's whole premise is a machine with no
usable GPU.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from .config import CONTEXT_TOKENS, MAX_TOKENS, MODELS_DIR, N_THREADS, TEMPERATURE, ModelSpec


def ensure_model(spec: ModelSpec, models_dir: Path = MODELS_DIR) -> Path:
    """Download the GGUF for `spec` if absent; return its local path. A local-only spec is never downloaded."""
    if spec.local_path:
        path = Path(spec.local_path)
        if not path.exists():
            raise FileNotFoundError(f"{spec.name}: put the GGUF at {path} (see finetune/README.md)")
        return path

    from huggingface_hub import hf_hub_download

    models_dir.mkdir(parents=True, exist_ok=True)
    path = hf_hub_download(
        repo_id=spec.repo_id,
        filename=spec.filename,
        local_dir=str(models_dir / spec.name),
    )
    return Path(path)


def load_model(spec: ModelSpec, models_dir: Path = MODELS_DIR):
    """Load a GGUF model for CPU inference. Returns a llama_cpp.Llama instance."""
    from llama_cpp import Llama

    model_path = ensure_model(spec, models_dir)
    return Llama(
        model_path=str(model_path),
        n_ctx=CONTEXT_TOKENS,
        n_threads=N_THREADS,
        n_gpu_layers=0,  # CPU only — this box has no usable GPU
        verbose=False,
    )


@dataclass(frozen=True)
class Generation:
    """One model response plus the timing/throughput we measure it by."""

    text: str
    latency_s: float
    completion_tokens: int

    @property
    def tokens_per_s(self) -> float:
        return self.completion_tokens / self.latency_s if self.latency_s else 0.0


def generate(llm, prompt: str) -> Generation:
    """Run a single greedy completion and record latency + tokens emitted."""
    start = time.perf_counter()
    out = llm.create_completion(
        prompt=prompt,
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
        stop=["\n\n", "Text:"],
    )
    latency = time.perf_counter() - start
    text = out["choices"][0]["text"]
    completion_tokens = int(out.get("usage", {}).get("completion_tokens", 0))
    return Generation(text=text, latency_s=latency, completion_tokens=completion_tokens)
