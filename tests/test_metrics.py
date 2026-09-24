from localswap.metrics import aggregate, is_empty, normalize, score_record, values_match


def test_normalize_collapses_case_and_whitespace():
    # Arrange / Act / Assert
    assert normalize("  Warung   Bu  Made ") == "warung bu made"
    assert normalize(250000) == "250000"
    assert normalize(None) == ""


def test_normalize_treats_numerically_equal_amounts_as_equal():
    # "36.00" and "36" are the same money; trailing zeros must not cost the model.
    assert normalize("36.00") == normalize("36")
    assert normalize("8.40") == normalize("8.4")
    assert normalize("84.20") == "84.2"


def test_normalize_leaves_integer_and_nondecimal_values_untouched():
    assert normalize("1850000") == "1850000"   # integer amount, no rounding
    assert normalize("2026-01-12") == "2026-01-12"  # date, has dashes not a bare decimal
    assert normalize("1.850.000") == "1.850.000"    # two dots — not a bare decimal


def test_score_record_matches_numerically_equal_amount():
    gold = {"amount": "36.00"}
    pred = {"amount": "36"}

    tally, exact = score_record(gold, pred)

    assert exact is True
    assert tally.correct == 1


def test_is_empty_only_for_blank_values():
    assert is_empty("")
    assert is_empty("   ")
    assert is_empty(None)
    assert not is_empty("0")


def test_score_record_perfect_match_is_exact():
    gold = {"vendor": "AWS", "amount": "84.20"}
    pred = {"vendor": "aws", "amount": "84.20"}  # case difference tolerated

    tally, exact = score_record(gold, pred)

    assert exact is True
    assert tally.correct == 2
    assert tally.predicted == 2
    assert tally.gold == 2
    assert tally.f1 == 1.0


def test_score_record_counts_missing_and_spurious_fields():
    gold = {"vendor": "Grab", "date": "2026-02-03"}
    pred = {"vendor": "Grab", "date": ""}  # missed the date

    tally, exact = score_record(gold, pred)

    assert exact is False
    assert tally.correct == 1  # vendor only
    assert tally.gold == 2     # both gold fields were non-empty
    assert tally.predicted == 1
    assert tally.recall == 0.5


def test_correctly_left_blank_is_not_penalized():
    gold = {"vendor": "Blue Bird", "date": ""}
    pred = {"vendor": "Blue Bird", "date": ""}

    tally, exact = score_record(gold, pred)

    assert exact is True
    assert tally.gold == 1       # date wasn't expected
    assert tally.predicted == 1
    assert tally.correct == 1


def test_aggregate_computes_micro_f1_and_exact_rate():
    pairs = [
        ({"a": "1", "b": "x"}, {"a": "1", "b": "x"}),   # exact
        ({"a": "2", "b": "y"}, {"a": "2", "b": "z"}),   # b wrong
    ]

    tally, exact_rate = aggregate(pairs)

    assert exact_rate == 0.5
    assert tally.correct == 3   # a,b + a
    assert tally.gold == 4
    assert tally.predicted == 4
    assert abs(tally.f1 - 0.75) < 1e-9


def test_values_match_exact_by_default():
    assert values_match("GitHub", "github") is True
    assert values_match("GitHub", "GitHub Copilot") is False  # not fuzzy


def test_values_match_fuzzy_accepts_containment_either_direction():
    assert values_match("GitHub", "GitHub Copilot", fuzzy=True) is True
    assert values_match("namecheap.com", "Namecheap", fuzzy=True) is True
    assert values_match("Google Workspace", "Google", fuzzy=True) is True


def test_values_match_fuzzy_never_matches_blank():
    assert values_match("Anthropic", "", fuzzy=True) is False
    assert values_match("", "Anything", fuzzy=True) is False


def test_score_record_fuzzy_field_only_applies_to_named_field():
    gold = {"vendor": "GitHub", "category": "software"}
    pred = {"vendor": "GitHub Copilot", "category": "soft"}  # category must stay strict

    tally, exact = score_record(gold, pred, fuzzy_fields=frozenset({"vendor"}))

    assert exact is False               # category "soft" != "software"
    assert tally.correct == 1           # vendor fuzzy-matches, category does not


def test_aggregate_respects_fuzzy_fields():
    pairs = [({"vendor": "GitHub"}, {"vendor": "GitHub Copilot"})]

    strict_tally, strict_exact = aggregate(pairs)
    fuzzy_tally, fuzzy_exact = aggregate(pairs, fuzzy_fields=frozenset({"vendor"}))

    assert strict_exact == 0.0
    assert fuzzy_exact == 1.0


def test_aggregate_handles_empty_input():
    tally, exact_rate = aggregate([])

    assert exact_rate == 0.0
    assert tally.f1 == 0.0
