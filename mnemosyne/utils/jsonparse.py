"""Tolerant JSON-object parsing for LLM replies."""

import json

_DECODER = json.JSONDecoder()


def parse_json_object(text: object) -> dict:
    """Return the JSON object contained in an LLM reply.

    Providers without enforced JSON output may wrap the object in a Markdown
    code fence or surround it with prose, so when the reply is not plain JSON
    the first decodable object found in it is used.

    Raises:
        ValueError: If the reply is not text, or contains no JSON object.
    """
    if not isinstance(text, str):
        raise ValueError(f"expected a text reply, got {type(text).__name__}")

    stripped = text.strip()
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        parsed = None
    else:
        if isinstance(parsed, dict):
            return parsed
        raise ValueError(f"expected a JSON object, got {type(parsed).__name__}")

    start = stripped.find("{")
    while start != -1:
        try:
            parsed, _ = _DECODER.raw_decode(stripped, start)
        except json.JSONDecodeError:
            start = stripped.find("{", start + 1)
            continue
        return parsed
    raise ValueError("reply contains no JSON object")
