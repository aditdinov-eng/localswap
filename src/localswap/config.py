"""Tunable knobs and the model registry.

Model entries are data, not code: each is a (repo_id, filename) pointer to a GGUF on the
Hugging Face Hub. The trending 2026 candidates change fast, so edit `CANDIDATE_MODELS`
freely — the harness treats them as a list. `SMOKE_MODEL` is a tiny model used only to
prove the pipeline runs end-to-end on a CPU without a multi-gigabyte download.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# --- paths -----------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = Path(os.environ.get("LOCALSWAP_MODELS_DIR", PROJECT_ROOT / "models"))
RESULTS_DIR = Path(os.environ.get("LOCALSWAP_RESULTS_DIR", PROJECT_ROOT / "results"))
DATASET_PATH = PROJECT_ROOT / "data" / "dataset.jsonl"

# --- generation defaults (greedy, short: extraction, not chat) -------------
MAX_TOKENS = 256
TEMPERATURE = 0.0
CONTEXT_TOKENS = 2048
N_THREADS = int(os.environ.get("LOCALSWAP_THREADS", os.cpu_count() or 4))

# --- the schema the models must fill (an expense/invoice line) -------------
SCHEMA_FIELDS = ["vendor", "amount", "currency", "date", "category"]

# The business's fixed category taxonomy. Telling the model this is legitimate task
# specification (you'd configure it in production), not test-set leakage.
CATEGORY_VALUES = ["meals", "transport", "software", "office", "marketing", "gifts", "fees"]

# Per-field output contract, injected into the prompt so the model emits values in the
# shape the gold labels use. This is where the domain rules live — extract.py stays generic.
SCHEMA_FIELD_SPECS = {
    "vendor": 'the business or person paid, as written; "" if none stated',
    "amount": (
        "the numeric amount only, no currency symbol. A dot is a thousands separator in "
        'Indonesian amounts — keep every digit ("Rp 1.850.000" -> "1850000"). Expand '
        '"rb"/"ribu"/"k" as thousands ("55rb" -> "55000"). Keep a genuine decimal as-is '
        '("84.20").'
    ),
    "currency": "ISO code: IDR for rupiah/Rp/rb/k, otherwise USD, EUR, or GBP",
    "date": 'ISO format YYYY-MM-DD; "" if the text states no date',
    "category": "exactly one of: " + ", ".join(CATEGORY_VALUES),
}

# Fields scored with containment instead of exact match. Vendor names are open-ended
# ("GitHub" vs "GitHub Copilot", "Namecheap" vs "namecheap.com"), so a substring match is
# the fair call. Everything else (amount/currency/date/category) stays strict.
FUZZY_MATCH_FIELDS = frozenset({"vendor"})

# --- pass/fail gate --------------------------------------------------------
# A local model "can replace the API" for this task when it clears these bars.
GATE_MIN_F1 = 0.80
GATE_MIN_EXACT = 0.60
GATE_MAX_P95_LATENCY_S = 20.0  # generous: CPU-only, 2017-era hardware

# Cost of the API baseline this local run would replace, per 1k extractions (USD).
# Purely illustrative for the report's savings column; edit to your provider's price.
API_COST_PER_1K_USD = 3.0


@dataclass(frozen=True)
class ModelSpec:
    """A pointer to one GGUF model on the Hugging Face Hub."""

    name: str
    repo_id: str
    filename: str
    note: str = ""
    # A GGUF already on disk (e.g. a fine-tune downloaded from Kaggle). When set, nothing is downloaded.
    local_path: str = ""


# Tiny model to validate the full flow fast on CPU (official Qwen GGUF, ~350 MB at Q4).
SMOKE_MODEL = ModelSpec(
    name="qwen2.5-0.5b",
    repo_id="Qwen/Qwen2.5-0.5B-Instruct-GGUF",
    filename="qwen2.5-0.5b-instruct-q4_k_m.gguf",
    note="smoke test only — too small to trust on real extraction",
)

# The real candidates. Verify filenames with `localswap pull` before a scoring run;
# GGUF repos rename quant files often. Swap in the 2026 trending picks you want to test.
CANDIDATE_MODELS = [
    ModelSpec(
        name="qwen2.5-3b",
        repo_id="Qwen/Qwen2.5-3B-Instruct-GGUF",
        filename="qwen2.5-3b-instruct-q4_k_m.gguf",
        note="strong small all-rounder, comfortable in 16 GB RAM on CPU",
    ),
    ModelSpec(
        name="qwen2.5-7b",
        # Official Qwen repo splits Q4_K_M into part-files; bartowski ships a single-file
        # quant that the one-shot downloader can fetch directly.
        repo_id="bartowski/Qwen2.5-7B-Instruct-GGUF",
        filename="Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        note="the practical local default; slower on CPU but higher quality",
    ),
]


# The LoRA fine-tune from finetune/lora_extraction.ipynb, downloaded by hand into models/.
FINETUNED_MODELS = [
    ModelSpec(
        name="qwen2.5-3b-lora",
        repo_id="",
        filename="qwen2.5-3b-expense-lora-q4_k_m.gguf",
        note="Qwen2.5-3B + LoRA on 1,000 generated lines (finetune/), same Q4_K_M quant as the base 3B",
        local_path=str(MODELS_DIR / "qwen2.5-3b-lora" / "qwen2.5-3b-expense-lora-q4_k_m.gguf"),
    ),
]


def all_models() -> list[ModelSpec]:
    """Registry order used when no explicit model is chosen: smoke, candidates, then any fine-tune on disk."""
    on_disk = [m for m in FINETUNED_MODELS if Path(m.local_path).exists()]
    return [SMOKE_MODEL, *CANDIDATE_MODELS, *on_disk]


def find_model(name: str) -> ModelSpec | None:
    """Look up a model spec by its short name (a fine-tune is found even before its file exists)."""
    return next((m for m in [SMOKE_MODEL, *CANDIDATE_MODELS, *FINETUNED_MODELS] if m.name == name), None)
