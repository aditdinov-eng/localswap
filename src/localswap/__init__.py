"""localswap — can a free local LLM replace a paid API?

A CPU-only evaluation harness that pits small open-weight GGUF models against a
structured-extraction task (messy text -> clean JSON) and reports the numbers that
actually decide a swap: field-level F1, latency, throughput, and cost.
"""

__version__ = "0.1.0"
