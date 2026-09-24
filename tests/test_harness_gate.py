"""Harness + gate tests using a fake generator — no model download, no C++ runtime."""

from localswap.dataset import Example
from localswap.gate import check
from localswap.harness import ModelReport, _percentile, evaluate_model
from localswap.metrics import FieldTally
from localswap.runner import Generation

FIELDS = ["vendor", "amount"]

EXAMPLES = [
    Example(text="Paid $10 to Bob", fields={"vendor": "Bob", "amount": "10"}),
    Example(text="Paid $20 to Amy", fields={"vendor": "Amy", "amount": "20"}),
]


def _perfect_generator(prompt: str) -> Generation:
    # Echo the right answer for whichever example's text is in the prompt.
    if "Bob" in prompt:
        text = '{"vendor": "Bob", "amount": "10"}'
    else:
        text = '{"vendor": "Amy", "amount": "20"}'
    return Generation(text=text, latency_s=1.0, completion_tokens=12)


def _blank_generator(prompt: str) -> Generation:
    return Generation(text="I cannot help with that", latency_s=2.0, completion_tokens=5)


def test_percentile_nearest_rank():
    assert _percentile([1.0, 2.0, 3.0, 4.0], 50) == 2.0
    assert _percentile([1.0, 2.0, 3.0, 4.0], 95) == 4.0
    assert _percentile([], 50) == 0.0


def test_evaluate_model_perfect_run():
    report = evaluate_model("fake", _perfect_generator, EXAMPLES, FIELDS)

    assert report.n == 2
    assert report.f1 == 1.0
    assert report.exact_rate == 1.0
    assert report.mean_tokens_per_s == 12.0
    assert report.p95_latency_s == 1.0


def test_evaluate_model_failing_run_scores_zero():
    report = evaluate_model("fake", _blank_generator, EXAMPLES, FIELDS)

    assert report.f1 == 0.0
    assert report.exact_rate == 0.0


def test_gate_passes_a_strong_report():
    strong = ModelReport(
        model="good",
        n=10,
        tally=FieldTally(correct=45, predicted=50, gold=50),  # F1 ~0.9
        exact_rate=0.8,
        latencies=[5.0] * 10,
        tokens_per_s=[30.0] * 10,
    )

    result = check(strong)

    assert result.passed is True
    assert result.reasons == []


def test_gate_fails_and_reports_each_broken_bar():
    weak = ModelReport(
        model="bad",
        n=10,
        tally=FieldTally(correct=10, predicted=50, gold=50),  # F1 ~0.33
        exact_rate=0.1,
        latencies=[99.0] * 10,  # blows the latency ceiling
        tokens_per_s=[1.0] * 10,
    )

    result = check(weak)

    assert result.passed is False
    assert len(result.reasons) == 3  # F1, exact, latency all fail
