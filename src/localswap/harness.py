"""Run a model over the gold set and collect the numbers a swap decision needs.

`evaluate_model` is split from the inference call so it can be unit-tested with a fake
generator (any callable prompt -> Generation) — no C++ runtime or model download needed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .config import (
    API_COST_PER_1K_USD,
    FUZZY_MATCH_FIELDS,
    SCHEMA_FIELD_SPECS,
    SCHEMA_FIELDS,
    ModelSpec,
)
from .dataset import Example
from .extract import build_prompt, parse_json
from .metrics import FieldTally, aggregate
from .runner import Generation


def _percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile of `values` (pct in [0, 100]); 0.0 for an empty list."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, min(len(ordered), round(pct / 100 * len(ordered))))
    return ordered[rank - 1]


@dataclass(frozen=True)
class ModelReport:
    """Everything measured for one model over the gold set."""

    model: str
    n: int
    tally: FieldTally
    exact_rate: float
    latencies: list[float] = field(default_factory=list)
    tokens_per_s: list[float] = field(default_factory=list)

    @property
    def f1(self) -> float:
        return self.tally.f1

    @property
    def p50_latency_s(self) -> float:
        return _percentile(self.latencies, 50)

    @property
    def p95_latency_s(self) -> float:
        return _percentile(self.latencies, 95)

    @property
    def mean_tokens_per_s(self) -> float:
        return sum(self.tokens_per_s) / len(self.tokens_per_s) if self.tokens_per_s else 0.0

    @property
    def cost_per_1k_usd(self) -> float:
        """Local inference is free; the API baseline is not. This is the number to beat."""
        return 0.0

    @property
    def api_savings_per_1k_usd(self) -> float:
        return API_COST_PER_1K_USD - self.cost_per_1k_usd


# A generator turns a prompt into a Generation. Real one wraps llama_cpp; tests fake it.
Generator = Callable[[str], Generation]


def evaluate_model(
    name: str,
    generate_fn: Generator,
    examples: list[Example],
    fields: list[str] = SCHEMA_FIELDS,
    field_specs: dict | None = SCHEMA_FIELD_SPECS,
) -> ModelReport:
    """Score one model: prompt it per example, parse JSON, tally fields and timings."""
    pairs: list[tuple[dict, dict]] = []
    latencies: list[float] = []
    tps: list[float] = []
    for example in examples:
        gen = generate_fn(build_prompt(fields, example.text, field_specs))
        predicted = parse_json(gen.text, fields)
        pairs.append((example.fields, predicted))
        latencies.append(gen.latency_s)
        tps.append(gen.tokens_per_s)
    tally, exact_rate = aggregate(pairs, FUZZY_MATCH_FIELDS)
    return ModelReport(
        model=name,
        n=len(examples),
        tally=tally,
        exact_rate=exact_rate,
        latencies=latencies,
        tokens_per_s=tps,
    )


def run_model(spec: ModelSpec, examples: list[Example]) -> ModelReport:
    """Load `spec` for CPU inference and evaluate it (the real, download-and-run path)."""
    from .runner import generate, load_model

    llm = load_model(spec)
    return evaluate_model(spec.name, lambda prompt: generate(llm, prompt), examples)
