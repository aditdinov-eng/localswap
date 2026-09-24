# localswap — can a free local model replace the API?

Task: structured extraction (20 items) · CPU-only · gate: F1 ≥ 0.80, exact ≥ 0.60.
API baseline being replaced: $3.00/1k extractions.

| Model | F1 | Exact | p50 (s) | p95 (s) | tok/s | $/1k | Swap? |
|---|---|---|---|---|---|---|---|
| qwen2.5-7b | 0.973 | 0.800 | 7.3 | 8.8 | 4.7 | $0.00 | ✅ |

**Verdict:** qwen2.5-7b clears the bar — a free local swap holds.