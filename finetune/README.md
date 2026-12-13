# LoRA fine-tune: can a tuned 3B do what only the 7B could?

localswap's leaderboard ends with a plateau. Qwen2.5-3B reached F1 0.884 but stuck at 0.50
exact-match on the 20 gold expense lines, short of the 0.60 bar, and the remaining errors were
the model's (dropped digits in long amounts, blank vendors), not the prompt's or the metric's.
Qwen2.5-7B cleared the bar. This folder tests the other way out: teach the 3B the task with a
LoRA fine-tune, then score it with the same prompt, parser, metrics and gate.

**Status (2026-11-21): trained once on a free Kaggle T4. The fine-tuned 3B passes localswap's full
gate on this PC's CPU (F1 0.979, exact 0.900, p95 7.2 s), the gate only the 7B had passed.**

## Retrain with ".00" amounts and tolls (2026-12-08)

`synth.py` gained foreign amounts ending ".00" and toll lines (commit a76121e). Same notebook, same
Kaggle T4 x2, kernel version 4. Reports in `results-2026-12-08/`; the 2026-11-21 GGUF is kept in
`models/qwen2.5-3b-lora-2026-11-21/`.

| Run | Set | F1 | Exact | p95 | Before (2026-11-21) |
|---|---|---|---|---|---|
| GPU fp16 | 20 gold | 1.000 | 1.000 | | 0.989 / 0.950 |
| GPU fp16 | 20 fresh | 0.989 | 0.950 | | not run |
| CPU Q4_K_M | 20 gold | 0.989 | 0.950 | 9.9 s | 0.979 / 0.900 / 7.2 s |
| CPU Q4_K_M | 20 fresh | 0.978 | 0.900 | 9.6 s | 0.968 / 0.850 / 12.4 s |

Held-out generated lines: 100 of 100 exact. Both targeted misses are fixed on GPU: "$36.00" now
reads 36.00 (was 36000) and the toll line is filed under transport (was gifts). The one wrong
field left on GPU is "Cetak kartu nama" (office, gold says marketing), the arguable label. The CPU
runs print no per-line misses, so the CPU misses are not named here. CPU scoring needs
`llama-cpp-python==0.3.19`: 0.3.38 from PyPI crashes on this Ryzen 5 1600 with 0xc000001d
(illegal instruction).

## On CPU, through the real gate (this PC, 2026-11-21)

`localswap run --model qwen2.5-3b-lora`: the Q4_K_M GGUF through llama.cpp on the 2017 Ryzen 5
1600, same prompt, metric and gate as every leaderboard row.

| Model | F1 | Exact | p50 | p95 | tok/s | Gate |
|---|---|---|---|---|---|---|
| Qwen2.5-3B, base (leaderboard row 4) | 0.884 | 0.500 | | 20.4 s | | fail |
| Qwen2.5-7B (leaderboard row 5) | 0.973 | 0.800 | 7.3 s | 8.8 s | 4.7 | pass |
| **Qwen2.5-3B + LoRA** | **0.979** | **0.900** | 4.8 s | 7.2 s | 8.1 | **pass** |

So the fine-tuned 3B scores higher than the 7B on these 20 lines and answers faster (p95 7.2 s
against 8.8 s), from a file of 1.93 GB.

Quantizing to Q4_K_M cost one line against the fp16 run below (18 of 20 against 19 of 20). The two
misses on CPU:
- "Dinner with the team at Locavore, total 1.850.000 IDR" came out as "185000": one digit
  dropped in a long amount, the same error that held the base 3B at 0.50.
- "Google Workspace 6 users x $6 = $36.00" came out as "3600" (the fp16 run gave "36000").

## A fresh test: 20 lines written after training (`data/holdout-2026-11-21.jsonl`)

The 20 gold lines were read before the training templates were written, so they are not a clean
test. These 20 were written after training, in shapes the templates never use: Bahasa month names
("3 Maret 2026"), two amounts in one line ("2x Rp 30.000 = Rp 60.000"), comma thousands in rupiah
("IDR 2,350,000"), "@ Rp 450.000 = Rp 2.250.000", "/mo", a euro sign. `tests/test_holdout.py`
checks that no line and no vendor appears in the gold set or in the 1,200 generated lines.

`localswap run --model qwen2.5-3b-lora --data data/holdout-2026-11-21.jsonl` (CPU, Q4_K_M):

| Test set | F1 | Exact | p50 | p95 | Gate |
|---|---|---|---|---|---|
| 20 gold lines | 0.979 | 0.900 | 4.8 s | 7.2 s | pass |
| 20 fresh lines | 0.968 | 0.850 | 7.5 s | 12.4 s | pass |

Exact-match dropped by one line on data it had never seen, and it still clears the bar. The three
misses:
- "JetBrains … €289.00" came out as "28900". This is the third time ".00" was read as an
  Indonesian thousands separator (after "$36.00" on the gold set). The cause is in the training
  data: foreign amounts get random cents, so only 1 of the 292 foreign-currency training lines
  ends in ".00", while rupiah amounts written "x.000" are everywhere.
- "Toll Bali Mandara 2x Rp 30.000 = Rp 60.000" was filed under gifts. No training line mentions a
  toll. (Its amount, the 60,000 total, was right.)
- "Cetak kartu nama … Percetakan Mega Jaya" (printing business cards) was filed under office, not
  marketing. That label is arguable.

Next fix if this goes further: add ".00" foreign amounts and toll/road phrases to `synth.py`,
retrain, and re-score both sets. Baselines on the fresh lines (base 3B, 7B) were not run: neither
GGUF is on this PC (about 2 GB and 4.7 GB to download).

The base 3B row comes from the earlier leaderboard runs (its p50 and tok/s were not in the
README); llama.cpp ran from a separate Python 3.13 environment this time, because
`localswap/.venv` is Python 3.15 and has no prebuilt `llama-cpp-python`.

## Result (Kaggle T4 x2, 2026-11-21)

Both rows: the same 20 gold lines, the same prompt, parser and metrics (localswap's
`evaluate_model`), fp16 through `transformers` on the GPU. Reports in `results-2026-11-21/`.

| Model | F1 | Exact | Quality bar (F1 0.80, exact 0.60) |
|---|---|---|---|
| Qwen2.5-3B-Instruct, base | 0.827 | 0.350 (7 of 20) | fail |
| Qwen2.5-3B + LoRA | **0.989** | **0.950** (19 of 20) | pass |

- Held-out generated lines: 0.990 exact (99 of 100). Training loss fell from 0.84 to 0.0004
  over 2 epochs (64 steps, about 19.5 minutes on the T4; the whole notebook took about 41 minutes).
- What the base model got wrong: it left the vendor blank on 11 of the 20 lines and dropped the
  decimal point in foreign amounts ("$84.20" -> "8420", 7 lines), and it put "Jan 25" in 2023.
- What the fine-tune still gets wrong: one line. "Google Workspace 6 users x $6 = $36.00" came
  out as "36000": it read ".00" as an Indonesian thousands separator. The other differences in
  its report ("namecheap.com", "Taxi Blue Bird", "GitHub Copilot") are vendor strings that the
  harness scores by containment, so they count as correct.
- The Q4_K_M GGUF is 1.93 GB (5.0 bits per weight), down from 6.18 GB at f16.

Note the base score here (exact 0.350) is lower than the leaderboard's 3B (0.500): that row was
the Q4_K_M GGUF through llama.cpp on CPU, this one is fp16 through `transformers`. The fair
comparison is between the two rows above, which ran the same way.

## How it works

1. **Training data** (`python -m localswap.synth --out finetune/data`): 1,000 train and 200
   validation lines from templates, labels known by construction and following
   `data/schema.md`. Each row carries the exact prompt the harness sends at eval time. No gold
   line and no gold vendor is in it (the vendor field is scored by containment, so even a
   substring would leak); `tests/test_synth.py` checks that. Mix: 70% rupiah in every written
   form (`Rp 1.250.000`, `250k`, `55rb`, `201 ribu`, `IDR 95000`), 30% USD/EUR/GBP, a quarter
   with no date, about one in eight with no vendor, a fifth in Bahasa (measured on the
   seed-7 train split: 70.8%, 24.7%, 12.2%, 20.8%).
2. **Training** (`train.py`): QLoRA on Qwen2.5-3B-Instruct, 4-bit base, LoRA rank 16 on every
   attention and MLP projection, 2 epochs, learning rate 2e-4, loss on the JSON answer only.
   Plain `transformers` + `peft` with its own label masking, so a TRL release can't break it.
   It then merges the adapter into the full-precision base for export.
3. **Scoring on the gold set** (`eval_gold.py`): localswap's own `evaluate_model` with a
   `transformers` generator in place of llama.cpp. The notebook scores the base 3B and the
   fine-tuned 3B the same way, so the comparison is fair even before any GGUF exists.
4. **Export** (notebook step 4): llama.cpp converts the merged model to GGUF and quantizes it to
   Q4_K_M, the same quantization as the base 3B on the leaderboard.
5. **CPU scoring at home**: put the GGUF at
   `models/qwen2.5-3b-lora/qwen2.5-3b-expense-lora-q4_k_m.gguf`, then
   `localswap run --model qwen2.5-3b-lora`. That adds the CPU latency the gate's p95 bar needs.

## Run it

1. Open `lora_extraction.ipynb` on Kaggle (New Notebook > File > Import) or Colab (File >
   Upload). It carries everything it needs: the localswap package, the gold set, the data and
   both scripts, packed into one cell.
2. Kaggle: Settings > Accelerator > GPU T4 x2 or P100, Internet on. Colab: Runtime > Change
   runtime type > T4 GPU. Run All.
3. Download `qwen2.5-3b-expense-lora-q4_k_m.gguf` (about 2 GB) and `lora_results.zip`.

After changing `synth.py`, `train.py`, `eval_gold.py` or the gold set, regenerate the data and
rebuild the notebook: `python -m localswap.synth --out finetune/data` then
`python finetune/build_notebook.py`.

## What was checked before sharing it

- `tests/test_synth.py`: no leak into the gold set, labels follow the schema, each amount label
  matches what is written, the prompt is the eval prompt, each completion parses back to its
  fields, the mix includes the hard cases, the same seed gives the same data.
- A CPU smoke run of `train.py` on Qwen2.5-0.5B (3 steps on 16 rows): training, the held-out
  check, saving the adapter and the merge all ran. `eval_gold.py` scored that merged model
  through localswap's harness. These smoke scores mean nothing; they only prove the plumbing.
- The notebook's unpack cell, run in an empty folder: the files land where the scripts expect
  them, and the archive is checked member by member before extraction.

## Not checked yet

- A second training run with another seed, and a test set written fresh after training. This
  is the real open question: the 20 gold lines are all the test there is.
- Larger or messier inputs (multi-line receipts, several amounts in one line).

To score on CPU here: `localswap/.venv` (Python 3.15) has no prebuilt `llama-cpp-python` and this
PC has no C++ compiler, so make a Python 3.13 venv and install the CPU wheel:
`uv venv --python 3.13 <dir>`, then `uv pip install --python <dir>/Scripts/python.exe
--only-binary llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
--index-strategy unsafe-best-match llama-cpp-python huggingface-hub`, then
`uv pip install --python <dir>/Scripts/python.exe --no-deps -e .`.

The QLoRA training and the GGUF export ran on Kaggle without changes on 2026-11-21.

## Limits to keep in mind

- The training lines come from templates written after reading the 20 gold lines, so their
  style is closer to the gold set than truly fresh data would be. Vendors and exact lines are
  kept apart, while the phrasing overlaps. A clean result here shows the model learned this schema, and a
  second, newly written test set would be the stronger proof.
- 20 gold lines: one line is 5 points of exact-match.
- Some generated pairs read oddly ("Parking at Kura-Kura Bus"); the labels are still right.
