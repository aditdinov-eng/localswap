"""Field-level scoring for structured extraction.

The unit of truth is a *field*: given a gold record and a predicted record over the
same schema, each field is either correct (normalized values match) or not. We report
micro precision/recall/F1 across every field of every item, plus the exact-match rate
(share of items where every field is correct) — the number a buyer actually cares about
when deciding whether a local model can replace an API call.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# A bare decimal number (no separators), e.g. "36.00", "8.40". Used to treat numerically
# equal amounts as equal: "36.00" and "36" are the same money, so the metric must not
# penalize the model for the trailing zeros.
_DECIMAL = re.compile(r"\d+\.\d+")


def normalize(value: object) -> str:
    """Canonicalize a field value for comparison: str, strip, lowercase, collapse spaces.

    Bare decimals are additionally canonicalized by dropping trailing zeros (and a dangling
    point), so "36.00" == "36" and "8.40" == "8.4". This only touches strings that are purely
    a decimal number — words, ISO dates, and integer amounts are left untouched.
    """
    text = "" if value is None else str(value)
    text = " ".join(text.strip().lower().split())
    if _DECIMAL.fullmatch(text):
        text = text.rstrip("0").rstrip(".")
    return text


def is_empty(value: object) -> bool:
    """A field counts as 'not answered' when it normalizes to the empty string."""
    return normalize(value) == ""


def values_match(gold_val: object, pred_val: object, fuzzy: bool = False) -> bool:
    """Do two field values count as the same answer?

    Default is exact match after normalization. `fuzzy=True` (used for open-ended fields
    like vendor) also accepts a containment match either direction, so "GitHub" and
    "GitHub Copilot", or "Namecheap" and "namecheap.com", are treated as the same vendor.
    A blank on either side is never a match — that's a miss, not a fuzzy hit.
    """
    gold, pred = normalize(gold_val), normalize(pred_val)
    if not gold or not pred:
        return False
    if gold == pred:
        return True
    return fuzzy and (gold in pred or pred in gold)


@dataclass(frozen=True)
class FieldTally:
    """Confusion counts over individual fields (not whole records)."""

    correct: int = 0          # predicted a value that matches gold
    predicted: int = 0        # predicted a non-empty value
    gold: int = 0             # gold had a non-empty value

    def merge(self, other: "FieldTally") -> "FieldTally":
        return FieldTally(
            correct=self.correct + other.correct,
            predicted=self.predicted + other.predicted,
            gold=self.gold + other.gold,
        )

    @property
    def precision(self) -> float:
        return self.correct / self.predicted if self.predicted else 0.0

    @property
    def recall(self) -> float:
        return self.correct / self.gold if self.gold else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0


def score_record(
    gold: dict, predicted: dict, fuzzy_fields: frozenset[str] = frozenset()
) -> tuple[FieldTally, bool]:
    """Score one predicted record against gold over the union of their fields.

    Fields named in `fuzzy_fields` are compared with containment (see `values_match`);
    all others require exact normalized equality. Returns the field tally and whether the
    record is an exact match (every gold field present and correct, no spurious extras).
    """
    fields = set(gold) | set(predicted)
    correct = predicted_count = gold_count = 0
    exact = True
    for field in fields:
        gold_val = gold.get(field)
        pred_val = predicted.get(field)
        has_gold = not is_empty(gold_val)
        has_pred = not is_empty(pred_val)
        match = values_match(gold_val, pred_val, field in fuzzy_fields)
        correct += int(match)
        predicted_count += int(has_pred)
        gold_count += int(has_gold)
        if has_gold != has_pred or (has_gold and not match):
            exact = False
    return FieldTally(correct, predicted_count, gold_count), exact


def aggregate(
    pairs: list[tuple[dict, dict]], fuzzy_fields: frozenset[str] = frozenset()
) -> tuple[FieldTally, float]:
    """Aggregate (gold, predicted) pairs into a micro tally and exact-match rate."""
    total = FieldTally()
    exact_hits = 0
    for gold, predicted in pairs:
        tally, exact = score_record(gold, predicted, fuzzy_fields)
        total = total.merge(tally)
        exact_hits += int(exact)
    exact_rate = exact_hits / len(pairs) if pairs else 0.0
    return total, exact_rate
