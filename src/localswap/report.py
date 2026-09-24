"""Render model reports as a Markdown leaderboard.

One row per model, sorted best-F1 first, with the exact columns a swap decision turns on:
quality (F1, exact-match), speed (p50/p95 latency, tokens/s), and money (cost vs the API
baseline it would replace).
"""

from __future__ import annotations

from .config import API_COST_PER_1K_USD, GATE_MIN_EXACT, GATE_MIN_F1
from .gate import check
from .harness import ModelReport

_HEADER = (
    "| Model | F1 | Exact | p50 (s) | p95 (s) | tok/s | $/1k | Swap? |\n"
    "|---|---|---|---|---|---|---|---|"
)


def _row(report: ModelReport) -> str:
    verdict = "✅" if check(report).passed else "❌"
    return (
        f"| {report.model} "
        f"| {report.f1:.3f} "
        f"| {report.exact_rate:.3f} "
        f"| {report.p50_latency_s:.1f} "
        f"| {report.p95_latency_s:.1f} "
        f"| {report.mean_tokens_per_s:.1f} "
        f"| ${report.cost_per_1k_usd:.2f} "
        f"| {verdict} |"
    )


def render(reports: list[ModelReport]) -> str:
    """Build the full Markdown report for a set of model runs."""
    ranked = sorted(reports, key=lambda r: r.f1, reverse=True)
    n = ranked[0].n if ranked else 0
    lines = [
        "# localswap — can a free local model replace the API?",
        "",
        f"Task: structured extraction ({n} items) · CPU-only · "
        f"gate: F1 ≥ {GATE_MIN_F1:.2f}, exact ≥ {GATE_MIN_EXACT:.2f}.",
        f"API baseline being replaced: ${API_COST_PER_1K_USD:.2f}/1k extractions.",
        "",
        _HEADER,
    ]
    lines.extend(_row(r) for r in ranked)
    lines.append("")
    winners = [r.model for r in ranked if check(r).passed]
    if winners:
        lines.append(f"**Verdict:** {winners[0]} clears the bar — a free local swap holds.")
    else:
        lines.append("**Verdict:** no local model cleared the bar; keep the API for now.")
    return "\n".join(lines)
