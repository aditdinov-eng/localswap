from localswap.config import DATASET_PATH, SCHEMA_FIELDS
from localswap.dataset import load_dataset


def test_gold_set_loads_and_matches_schema():
    examples = load_dataset(DATASET_PATH)

    assert len(examples) >= 15  # enough to be meaningful
    for ex in examples:
        assert ex.text.strip(), "every example needs non-empty text"
        # Gold records only use declared schema fields.
        assert set(ex.fields).issubset(set(SCHEMA_FIELDS))


def test_amounts_are_canonical_digit_strings():
    # The labelling contract: amounts carry no thousands separators or symbols.
    for ex in load_dataset(DATASET_PATH):
        amount = ex.fields.get("amount", "")
        if amount:
            assert "." not in amount or amount.count(".") == 1
            assert "," not in amount
            assert amount.replace(".", "").isdigit()
