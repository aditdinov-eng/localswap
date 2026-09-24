"""The swap decision: does a model clear the bars that let it replace the API?

Kept separate from reporting so CI can call it directly and fail a run when quality
regresses. A model passes only if it clears F1, exact-match, AND the p95 latency ceiling.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import GATE_MAX_P95_LATENCY_S, GATE_MIN_EXACT, GATE_MIN_F1
from .harness import ModelReport


@dataclass(frozen=True)
class GateResult:
    """Whether a model may replace the API, with the specific reasons if not."""

    model: str
    passed: bool
    reasons: list[str]


def check(report: ModelReport) -> GateResult:
    """Evaluate one model report against the swap thresholds."""
    reasons: list[str] = []
    if report.f1 < GATE_MIN_F1:
        reasons.append(f"F1 {report.f1:.3f} < {GATE_MIN_F1:.2f}")
    if report.exact_rate < GATE_MIN_EXACT:
        reasons.append(f"exact-match {report.exact_rate:.3f} < {GATE_MIN_EXACT:.2f}")
    if report.p95_latency_s > GATE_MAX_P95_LATENCY_S:
        reasons.append(
            f"p95 latency {report.p95_latency_s:.1f}s > {GATE_MAX_P95_LATENCY_S:.1f}s"
        )
    return GateResult(model=report.model, passed=not reasons, reasons=reasons)
