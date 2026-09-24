"""The extraction task: turn one messy text line into a JSON record over a fixed schema.

Small models are chatty and inconsistent — they wrap JSON in prose, add code fences, or
trail commentary. `parse_json` is deliberately forgiving: it recovers the first balanced
JSON object from whatever the model emitted, so a correct answer isn't thrown away over
formatting. Everything here is pure (no model calls) so it can be unit-tested directly.
"""

from __future__ import annotations

import json

PROMPT_TEMPLATE = """You extract structured data from a single line of text.
Return ONLY a JSON object with exactly these keys: {keys}.
{rules}If a value is not present in the text, use an empty string "".
Do not add explanation, markdown, or extra keys.

Text: {text}
JSON:"""


def build_prompt(fields: list[str], text: str, field_specs: dict | None = None) -> str:
    """Render the extraction prompt for a schema and an input line.

    `field_specs` (field -> plain rule) is optional but decisive for constrained fields:
    without it, a small model has no way to know your category enum or that you want ISO
    currency codes, so it guesses free text and every record misses exact-match.
    """
    keys = ", ".join(fields)
    rules = ""
    if field_specs:
        spec_lines = [f"- {f}: {field_specs[f]}" for f in fields if f in field_specs]
        if spec_lines:
            rules = "Rules for each field:\n" + "\n".join(spec_lines) + "\n"
    return PROMPT_TEMPLATE.format(keys=keys, rules=rules, text=text)


def _find_json_span(raw: str) -> str | None:
    """Return the substring of the first balanced top-level {...} object, or None."""
    start = raw.find("{")
    if start == -1:
        return None
    depth = 0
    in_string = False
    escaped = False
    for i in range(start, len(raw)):
        char = raw[i]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return raw[start : i + 1]
    return None


def parse_json(raw: str, fields: list[str]) -> dict:
    """Best-effort parse of a model's raw output into a record over `fields`.

    Always returns a dict keyed exactly by `fields` (missing keys -> ""), so downstream
    scoring never has to guess. Extra keys the model invented are dropped.
    """
    result = {field: "" for field in fields}
    span = _find_json_span(raw)
    if span is None:
        return result
    try:
        parsed = json.loads(span)
    except json.JSONDecodeError:
        return result
    if not isinstance(parsed, dict):
        return result
    for field in fields:
        if field in parsed and parsed[field] is not None:
            result[field] = parsed[field]
    return result
