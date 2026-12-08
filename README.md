# localswap

**Can a free local model replace a paid LLM API?** A CPU-only evaluation harness that pits
small open-weight GGUF models against a real automation task — structured extraction of
expense/invoice lines into clean JSON — and reports the numbers a swap decision actually
turns on: field-level **F1**, **exact-match rate**, **latency** (p50/p95), **throughput**
(tokens/s), and **cost** ($0 local vs. the API baseline it would replace).

Built and run on a 2017 CPU with **no usable GPU** (Ryzen 5 1600, 16 GB RAM, GT 730). That
constraint is the point: if a quantized local model clears the bar *here*, the swap holds
anywhere.

## Why this exists

Teams pay per API call for tasks a small local model may already do well enough. "Well
enough" is an empirical question, not a vibe — so `localswap` measures it, with a pass/fail
gate you can wire into CI so quality can't silently regress.

## Results

On the 20-item gold set, CPU-only. Gate: **F1 ≥ 0.80, exact ≥ 0.60, p95 ≤ 20s.**

| # | Model | Change | F1 | Exact | p95 | Swap? |
|---|---|---|---|---|---|---|
| 1 | Qwen2.5-3B | raw prompt | 0.532 | 0.000 | 6.4s | ❌ |
| 2 | Qwen2.5-3B | + per-field output contract in prompt | 0.863 | 0.450 | 16.3s | ❌ |
| 3 | Qwen2.5-3B | + amount fixes (numeric-equal metric, ID thousands) | 0.853 | 0.450 | 20.0s | ❌ |
| 4 | Qwen2.5-3B | + fuzzy vendor matching | 0.884 | 0.500 | 20.4s | ❌ |
| 5 | **Qwen2.5-7B** | **same harness, prompt, and metric** | **0.973** | **0.800** | **8.8s** | ✅ |

**Verdict: yes — a free local model replaces the paid API for this task.** Qwen2.5-7B on a
2017 CPU with no usable GPU hits F1 0.973 / exact 0.800 / p95 8.8s at $0.

How to read the arc — this is the point of the project, not just the last row:

- Three **honest** fixes took the 3B from 0.00 to 0.50 exact-match, each one diagnosed with
  `eval/error_analysis.py` (per-field accuracy → which field blocks exact-match → why).
- The 3B then **plateaued at 0.50**: the remaining failures were genuine model capability
  (dropped digits in long amounts, blanked vendors), *not* things a fair metric or prompt
  could fix. Tuning further would have meant overfitting the eval — so it stopped.
- Swapping to **7B — identical prompt, metric, and gate** — cleared the bar decisively. The
  eval, not a hunch, picked the model. (Aside: 7B's p95 is *lower* than 3B's despite being
  slower per token — a better model is more decisive and emits fewer tokens.)

Numbers are reproducible with `localswap run --model qwen2.5-7b` (writes `results/report.md`).

**Then a fine-tune (2026-11-21):** the same 3B with a LoRA trained on 1,000 generated lines (no
gold line or vendor in them), one free Kaggle T4 run, scored with this same harness on CPU:

| # | Model | Change | F1 | Exact | p95 | Swap? |
|---|---|---|---|---|---|---|
| 6 | **Qwen2.5-3B + LoRA** | **fine-tuned, Q4_K_M** | **0.979** | **0.900** | **7.2s** | ✅ |

The 3B the eval stopped tuning at 0.50 exact now passes, ahead of the 7B on these 20 lines and at
a lower p95. One run on one 20-line set: see [`finetune/README.md`](finetune/README.md) for the
method, the two lines it still misses, and what is not proven yet.

## Quickstart

```bash
uv sync --extra dev
uv run pytest -q            # pure logic: metrics, JSON parsing, harness, gate

# Prove the whole pipeline end-to-end on a tiny model (~350 MB download, CPU):
uv run localswap smoke

# Run the real eval over every model in the registry, write results/report.md:
uv run localswap run                 # all models
uv run localswap run --model qwen2.5-3b --limit 10
```

`localswap pull --model qwen2.5-3b` downloads weights up front (and is how you verify a
GGUF repo/filename before a scoring run — quant filenames change often).

## How it works

```
data/dataset.jsonl        gold set: messy text  ->  verified JSON fields (see data/schema.md)
        │
src/localswap/
  config.py               model registry (repo_id + filename) · schema · gate thresholds
  runner.py               llama-cpp-python CPU inference + HF download (lazy imports)
  extract.py              prompt + forgiving JSON recovery from chatty model output
  metrics.py              field-level micro P/R/F1 + exact-match rate
  harness.py              model -> predictions -> ModelReport (quality + latency + tok/s)
  gate.py                 the swap decision: F1 / exact / p95-latency bars
  report.py               Markdown leaderboard, best-F1 first
  cli.py                  pull · run · smoke
        │
results/report.md         the leaderboard + verdict
```

The pure modules (`metrics`, `extract`, `harness`, `gate`) take no dependency on the C++
runtime — `harness.evaluate_model` accepts any `prompt -> Generation` callable, so the
whole scoring path is unit-tested with a fake generator, no model download required.

## Choosing models

`config.CANDIDATE_MODELS` is just data. Swap in the 2026 trending small models you want to
test (Qwen3, Gemma 4, MiniCPM5 …) as `(name, repo_id, filename)` GGUF pointers. Keep them
small enough for 16 GB RAM on CPU — anything past ~8B at Q4 gets painfully slow here.

## Tuning the bar

The gate lives in `config.py` (`GATE_MIN_F1`, `GATE_MIN_EXACT`, `GATE_MAX_P95_LATENCY_S`)
and the API price it compares against (`API_COST_PER_1K_USD`). One-line edits.

## License

MIT.
