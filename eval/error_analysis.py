"""Diagnose *which field* is blocking exact-match.

A middling F1 with exact-match = 0 usually means one field is systematically wrong
(a format mismatch), not that the model is incapable. This pass runs a model over the
gold set, then reports:

  1. per-field accuracy (where gold has a value) — the field with the lowest number is
     the prime suspect,
  2. how each field fails (wrong value vs. left blank),
  3. concrete gold-vs-predicted examples for the worst fields, and
  4. a full predictions dump to results/predictions.jsonl.

Run:  python eval/error_analysis.py --model qwen2.5-3b [--limit N]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from localswap.config import (  # noqa: E402
    FUZZY_MATCH_FIELDS,
    RESULTS_DIR,
    SCHEMA_FIELD_SPECS,
    SCHEMA_FIELDS,
    find_model,
)
from localswap.dataset import load_dataset  # noqa: E402
from localswap.extract import build_prompt, parse_json  # noqa: E402
from localswap.metrics import is_empty, values_match  # noqa: E402


@dataclass
class FieldStat:
    gold_present: int = 0
    correct: int = 0
    wrong: int = 0     # predicted a non-empty value that didn't match
    missed: int = 0    # gold had a value, model left it blank

    @property
    def accuracy(self) -> float:
        return self.correct / self.gold_present if self.gold_present else 1.0


def _collect(spec, items):
    """Run the model and return (records, field_stats). Lazy import keeps tests light."""
    from localswap.runner import generate, load_model

    llm = load_model(spec)
    stats: dict[str, FieldStat] = defaultdict(FieldStat)
    records = []
    for ex in items:
        gen = generate(llm, build_prompt(SCHEMA_FIELDS, ex.text, SCHEMA_FIELD_SPECS))
        pred = parse_json(gen.text, SCHEMA_FIELDS)
        wrong_fields = []
        for f in SCHEMA_FIELDS:
            gold_val, pred_val = ex.fields.get(f, ""), pred.get(f, "")
            if is_empty(gold_val):
                continue
            st = stats[f]
            st.gold_present += 1
            if is_empty(pred_val):
                st.missed += 1
                wrong_fields.append(f)
            elif values_match(gold_val, pred_val, f in FUZZY_MATCH_FIELDS):
                st.correct += 1
            else:
                st.wrong += 1
                wrong_fields.append(f)
        records.append({"text": ex.text, "gold": ex.fields, "pred": pred,
                         "raw": gen.text.strip(), "wrong_fields": wrong_fields})
    return records, stats


def _render(spec_name, records, stats) -> str:
    n = len(records)
    lines = [f"# localswap error analysis — {spec_name} ({n} items)", ""]
    lines.append("## Per-field accuracy (lower = the exact-match blocker)")
    lines.append("| Field | Accuracy | Correct | Wrong | Missed | Gold n |")
    lines.append("|---|---|---|---|---|---|")
    for f in sorted(SCHEMA_FIELDS, key=lambda x: stats[x].accuracy):
        s = stats[f]
        lines.append(f"| {f} | {s.accuracy:.2f} | {s.correct} | {s.wrong} | "
                     f"{s.missed} | {s.gold_present} |")

    # How often each field is the reason an item wasn't exact.
    blame: dict[str, int] = defaultdict(int)
    for r in records:
        for f in r["wrong_fields"]:
            blame[f] += 1
    exact = sum(1 for r in records if not r["wrong_fields"])
    lines += ["", f"Exact-match records: {exact}/{n}.",
              "Field appears in a failing item this many times:",
              ", ".join(f"{f}={blame[f]}" for f in SCHEMA_FIELDS
                        if blame[f]) or "(none)"]

    # Concrete examples for the two worst fields.
    worst = sorted(SCHEMA_FIELDS, key=lambda x: stats[x].accuracy)[:2]
    lines += ["", f"## Sample mismatches on worst fields: {', '.join(worst)}"]
    for f in worst:
        lines.append(f"\n### {f}")
        shown = 0
        for r in records:
            if f in r["wrong_fields"] and shown < 5:
                lines.append(f"- gold `{r['gold'].get(f, '')}` vs pred "
                             f"`{r['pred'].get(f, '')}`  ← _{r['text'][:60]}_")
                shown += 1
    return "\n".join(lines) + "\n"


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        rc = getattr(stream, "reconfigure", None)
        if rc:
            rc(encoding="utf-8")

    parser = argparse.ArgumentParser(prog="error_analysis")
    parser.add_argument("--model", required=True)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    spec = find_model(args.model)
    if spec is None:
        sys.exit(f"unknown model '{args.model}'")

    examples = load_dataset()
    items = examples[: args.limit] if args.limit else examples
    print(f"-> {spec.name}: analyzing {len(items)} items on CPU ...", flush=True)
    records, stats = _collect(spec, items)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "error_analysis.md").write_text(
        _render(spec.name, records, stats), encoding="utf-8")
    with (RESULTS_DIR / "predictions.jsonl").open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {RESULTS_DIR / 'error_analysis.md'} and predictions.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
