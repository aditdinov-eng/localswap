# Extraction schema & labelling notes

The task: turn one messy expense/invoice line into a clean JSON record. This mirrors the
real automation Utamation sells (invoicing, expense-bot, intake) — and it's the kind of
call teams currently pay a cloud LLM API to make. The question `localswap` answers: can a
free local model do it well enough to stop paying?

## Fields (`config.SCHEMA_FIELDS`)

| field | meaning | normalization the gold labels follow |
|---|---|---|
| `vendor` | who was paid | proper name as written; `""` if none stated |
| `amount` | numeric amount only | digits + optional decimal point; **no** thousands separators, no symbol |
| `currency` | ISO-ish code | `IDR`, `USD`, `EUR`, `GBP`; inferred from "rupiah"/"rb"/"k"/"Rp" → IDR |
| `date` | ISO `YYYY-MM-DD` | `""` when the line gives no date |
| `category` | expense bucket | lowercase: meals, transport, software, office, marketing, gifts, fees |

## Labelling rules

- **Amounts are strings of digits.** `Rp 250.000` and `250k` and `250000` all label to
  `"250000"`. `$84.20` labels to `"84.20"`. Scoring is exact string match after
  lowercasing/whitespace-collapse (see `metrics.normalize`), so keep amounts canonical.
- **Missing values are `""`,** never a guess. A line with no date gets `"date": ""`. This
  lets the metric separate "wrongly answered" from "correctly left blank."
- **Currency is inferred** from Indonesian money words (`Rp`, `rb`, `k`, `rupiah`) → `IDR`.
- Keep the set small on purpose — CPU inference is slow, and a few dozen well-chosen,
  ambiguity-rich items prove more than thousands of easy ones.

## Growing the set

Append JSONL lines of `{"text": ..., "fields": {...}}`. Re-run `localswap run`. Because the
gate lives in `config.py`, tightening the bar (e.g. F1 ≥ 0.85) is a one-line change.
