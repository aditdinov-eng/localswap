from localswap.extract import build_prompt, parse_json

FIELDS = ["vendor", "amount", "currency"]


def test_build_prompt_lists_all_keys_and_text():
    prompt = build_prompt(FIELDS, "Paid $10 to Bob")

    assert "vendor, amount, currency" in prompt
    assert "Paid $10 to Bob" in prompt


def test_build_prompt_without_specs_has_no_rules_block():
    prompt = build_prompt(FIELDS, "Paid $10 to Bob")

    assert "Rules for each field" not in prompt


def test_build_prompt_injects_field_rules_when_given():
    specs = {"currency": "ISO code: IDR/USD/EUR", "category": "one of: meals, transport"}

    prompt = build_prompt(["currency", "category"], "Lunch 55k", specs)

    assert "Rules for each field:" in prompt
    assert "- currency: ISO code: IDR/USD/EUR" in prompt
    assert "- category: one of: meals, transport" in prompt


def test_build_prompt_only_includes_rules_for_present_fields():
    specs = {"currency": "ISO code", "date": "YYYY-MM-DD"}

    prompt = build_prompt(["currency"], "Lunch 55k", specs)  # date not in fields

    assert "currency: ISO code" in prompt
    assert "YYYY-MM-DD" not in prompt


def test_parse_clean_json():
    raw = '{"vendor": "AWS", "amount": "84.20", "currency": "USD"}'

    result = parse_json(raw, FIELDS)

    assert result == {"vendor": "AWS", "amount": "84.20", "currency": "USD"}


def test_parse_json_wrapped_in_prose_and_code_fence():
    raw = 'Sure! Here is the JSON:\n```json\n{"vendor": "Grab", "amount": "95000", "currency": "IDR"}\n```\nHope that helps.'

    result = parse_json(raw, FIELDS)

    assert result["vendor"] == "Grab"
    assert result["amount"] == "95000"
    assert result["currency"] == "IDR"


def test_parse_json_missing_keys_filled_with_empty_string():
    raw = '{"vendor": "Netlify"}'

    result = parse_json(raw, FIELDS)

    assert result == {"vendor": "Netlify", "amount": "", "currency": ""}


def test_parse_json_drops_extra_keys():
    raw = '{"vendor": "Zoom", "amount": "15.99", "currency": "USD", "note": "ignore me"}'

    result = parse_json(raw, FIELDS)

    assert "note" not in result


def test_parse_json_handles_braces_inside_strings():
    raw = '{"vendor": "A {weird} name", "amount": "1", "currency": "USD"}'

    result = parse_json(raw, FIELDS)

    assert result["vendor"] == "A {weird} name"


def test_parse_garbage_returns_empty_record():
    result = parse_json("the model refused to answer", FIELDS)

    assert result == {"vendor": "", "amount": "", "currency": ""}


def test_parse_malformed_json_returns_empty_record():
    result = parse_json('{"vendor": "AWS", "amount":}', FIELDS)

    assert result == {"vendor": "", "amount": "", "currency": ""}
