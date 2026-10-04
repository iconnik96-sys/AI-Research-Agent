import pytest
import json
from app.utils.json_parser import clean_json_string, parse_llm_json


def test_clean_json_string_with_bold_keys():
    # Exact issue reported by the user: LLM returned **"summary":**
    malformed = (
        '{\n'
        '  "title": "GBDT vs DNN",\n'
        '  **"summary":** "Empirical studies show...",\n'
        '  "sections": [\n'
        '    {\n'
        '      "heading": "Background",\n'
        '      "content": "Tabular data...",\n'
        '      "citations": ["S1", "S2"]\n'
        '    }\n'
        '  ]\n'
        '}'
    )
    result = parse_llm_json(malformed)
    assert result["title"] == "GBDT vs DNN"
    assert result["summary"] == "Empirical studies show..."
    assert len(result["sections"]) == 1


def test_parse_llm_json_codeblock():
    raw = '```json\n{"title": "Test Report", "summary": "Summary"}\n```'
    parsed = parse_llm_json(raw)
    assert parsed == {"title": "Test Report", "summary": "Summary"}


def test_parse_llm_json_prose_wrapper():
    raw = 'Here is the report:\n{"title": "Wrapped Title", "summary": "Wrapped Summary"}\nHope this helps!'
    parsed = parse_llm_json(raw)
    assert parsed == {"title": "Wrapped Title", "summary": "Wrapped Summary"}


def test_parse_llm_json_trailing_commas():
    raw = '{"items": ["a", "b",], "summary": "Trailing comma test",}'
    parsed = parse_llm_json(raw)
    assert parsed["items"] == ["a", "b"]
    assert parsed["summary"] == "Trailing comma test"


def test_parse_llm_json_bold_key_variations():
    raw = '{\n  **"key1"**: "val1",\n  **key2:** "val2",\n  **"key3":** "val3"\n}'
    parsed = parse_llm_json(raw)
    assert parsed == {"key1": "val1", "key2": "val2", "key3": "val3"}


def test_parse_llm_json_invalid_raises():
    raw = 'This is completely unparseable garbage text with no braces'
    with pytest.raises(json.JSONDecodeError):
        parse_llm_json(raw)
