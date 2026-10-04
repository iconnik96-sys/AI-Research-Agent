import json
import re
from typing import Any, Dict, List, Union


def clean_json_string(text: str) -> str:
    """Clean and repair malformed JSON strings returned by LLMs.

    Handles:
    1. Markdown code fences (```json ... ``` or ``` ... ```)
    2. Surrounding narrative/prose text outside JSON object or array
    3. Markdown bolding/formatting around JSON keys (e.g. **"summary":**, **"key"**:, **key**:, etc.)
    4. Trailing commas before closing braces/brackets (, } or , ])
    """
    if not text:
        return text

    cleaned = text.strip()

    # Step 1: Remove markdown code fences if present
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*\n?", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\n?```$", "", cleaned)
        cleaned = cleaned.strip()

    # Step 2: Extract substring enclosed in outer { ... } or [ ... ]
    first_brace = cleaned.find("{")
    first_bracket = cleaned.find("[")

    if first_brace != -1 and (first_bracket == -1 or first_brace < first_bracket):
        last_brace = cleaned.rfind("}")
        if last_brace != -1 and last_brace > first_brace:
            cleaned = cleaned[first_brace : last_brace + 1]
    elif first_bracket != -1:
        last_bracket = cleaned.rfind("]")
        if last_bracket != -1 and last_bracket > first_bracket:
            cleaned = cleaned[first_bracket : last_bracket + 1]

    # Step 3: Repair markdown bolding/formatting on keys
    # Match **"key":** -> "key": or **"key"**: -> "key":
    cleaned = re.sub(r'\*\*("[\w_]+")\*\*\s*:', r'\1:', cleaned)
    cleaned = re.sub(r'\*\*("[\w_]+"):\*\*', r'\1:', cleaned)
    # Match **key:** -> "key": or **key**: -> "key":
    cleaned = re.sub(r'\*\*([\w_]+):\*\*', r'"\1":', cleaned)
    cleaned = re.sub(r'\*\*([\w_]+)\*\*\s*:', r'"\1":', cleaned)
    # Match *"key"*: -> "key": or *"key":* -> "key":
    cleaned = re.sub(r'\*("[\w_]+")\*\s*:', r'\1:', cleaned)
    cleaned = re.sub(r'\*("[\w_]+"):\*', r'\1:', cleaned)
    # Match "*key*": -> "key": or "**key**": -> "key":
    cleaned = re.sub(r'"[*_]+([\w_]+)[*_]+"\s*:', r'"\1":', cleaned)

    # Step 4: Remove trailing commas before closing braces or brackets
    cleaned = re.sub(r',(\s*[}\]])', r'\1', cleaned)

    return cleaned


def parse_llm_json(raw_content: str) -> Union[Dict[str, Any], List[Any]]:
    """Parse JSON output from LLM with automatic cleaning and repair for common LLM syntax flaws.

    Raises:
        json.JSONDecodeError: If string cannot be parsed even after cleaning attempts.
    """
    if not raw_content or not raw_content.strip():
        raise json.JSONDecodeError("Empty or whitespace-only response content", raw_content or "", 0)

    # First attempt: Try direct parse with strict=False
    try:
        return json.loads(raw_content, strict=False)
    except json.JSONDecodeError:
        pass

    # Second attempt: Clean codeblocks, extract JSON substring, repair keys and trailing commas
    cleaned = clean_json_string(raw_content)
    try:
        return json.loads(cleaned, strict=False)
    except json.JSONDecodeError:
        pass

    # Third attempt: Replace single-quoted keys if needed ('key': -> "key":)
    cleaned_sq = re.sub(r"'([\w_]+)'\s*:", r'"\1":', cleaned)
    return json.loads(cleaned_sq, strict=False)
