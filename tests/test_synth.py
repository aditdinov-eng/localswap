import json
import re

from localswap.config import CATEGORY_VALUES, DATASET_PATH, SCHEMA_FIELD_SPECS, SCHEMA_FIELDS
from localswap.dataset import load_dataset
from localswap.extract import build_prompt, parse_json
from localswap.synth import GOLD_VENDOR_STEMS, VENDORS, generate, write_splits

GOLD = load_dataset(DATASET_PATH)
GOLD_TEXTS = {ex.text for ex in GOLD}
GOLD_VENDORS = {ex.fields["vendor"].lower() for ex in GOLD if ex.fields["vendor"]}
ROWS = generate(1000, seed=7, exclude_texts=GOLD_TEXTS)


def test_no_vendor_can_leak_into_the_gold_set():
    # vendor is scored by containment, so a substring either way would count as a hit
    every_vendor = {v.lower() for pool in VENDORS.values() for v in pool}
    for v in every_vendor:
        for g in GOLD_VENDORS | set(GOLD_VENDOR_STEMS):
            assert g not in v and v not in g, f"{v!r} overlaps gold vendor {g!r}"


def test_every_gold_vendor_is_covered_by_the_stem_list():
    for g in GOLD_VENDORS:
        assert any(stem in g or g in stem for stem in GOLD_VENDOR_STEMS), g


def test_no_generated_text_is_a_gold_text_and_splits_are_disjoint(tmp_path):
    assert not {r["text"] for r in ROWS} & GOLD_TEXTS
    write_splits(tmp_path, GOLD_TEXTS, n_train=300, n_val=100, seed=3)
    train = [json.loads(l) for l in (tmp_path / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    val = [json.loads(l) for l in (tmp_path / "val.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(train) == 300 and len(val) == 100
    assert not {r["text"] for r in train} & {r["text"] for r in val}


def test_labels_follow_the_schema():
    for r in ROWS:
        f = r["fields"]
        assert list(f) == SCHEMA_FIELDS
        assert re.fullmatch(r"\d+(\.\d{2})?", f["amount"]), f
        assert f["currency"] in {"IDR", "USD", "EUR", "GBP"}
        assert f["date"] == "" or re.fullmatch(r"\d{4}-\d{2}-\d{2}", f["date"]), f
        assert f["category"] in CATEGORY_VALUES
        if f["vendor"]:
            assert f["vendor"] in r["text"]


def test_amount_label_matches_what_is_written():
    for r in ROWS:
        text, f = r["text"], r["fields"]
        if f["currency"] == "IDR":
            value = int(f["amount"])
            written = {str(value), f"{value:,}".replace(",", ".")}
            if value % 1000 == 0:
                written |= {f"{value // 1000}k", f"{value // 1000}rb", f"{value // 1000} ribu"}
            assert any(w in text for w in written), (text, f["amount"])
        else:
            assert f["amount"] in text, (text, f["amount"])


def test_prompt_is_the_eval_prompt_and_completion_parses_back():
    for r in ROWS[:200]:
        assert r["prompt"] == build_prompt(SCHEMA_FIELDS, r["text"], SCHEMA_FIELD_SPECS)
        assert r["completion"].endswith("\n\n")
        assert parse_json(r["completion"], SCHEMA_FIELDS) == r["fields"]


def test_mix_covers_the_hard_cases():
    texts = [r["text"] for r in ROWS]
    assert sum(1 for r in ROWS if r["fields"]["date"] == "") > 150  # missing dates
    assert sum(1 for r in ROWS if r["fields"]["vendor"] == "") > 30  # missing vendors
    assert any(re.search(r"\d+rb\b", t) for t in texts) and any("ribu" in t for t in texts)
    assert any(re.search(r"Rp ?\d{1,3}(\.\d{3})+", t) for t in texts)
    assert any(t.startswith("Bayar ") for t in texts)
    # round foreign prices ("289.00") and tolls: the two gaps the 2026-11-21 holdout exposed.
    # ROWS = generate(1000, seed=7) at the top of this file and texts = its "text" fields, so the
    # counts are fixed: measured 2026-11-21 as 308 foreign rows, 87 ending ".00", 54 toll lines.
    foreign = [r for r in ROWS if r["fields"]["currency"] != "IDR"]
    assert len(foreign) > 200
    assert sum(1 for r in foreign if r["fields"]["amount"].endswith(".00")) / len(foreign) > 0.15
    assert sum(1 for t in texts if "toll" in t.lower() or " tol" in t.lower()) > 10


def test_same_seed_same_data():
    assert generate(50, seed=11) == generate(50, seed=11)
