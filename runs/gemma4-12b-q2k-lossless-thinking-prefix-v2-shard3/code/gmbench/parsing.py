"""Extract one JSON answer without repairing its syntax or choosing between answers."""

import re

from .data import strict_json

LEGACY_PARSER = "strict-json-v1"
RESPONSE_PARSER = "json-extract-v1"
PARSERS = (LEGACY_PARSER, RESPONSE_PARSER)


def parse_response(content, parser=RESPONSE_PARSER):
    if parser not in PARSERS:
        raise ValueError(f"Unknown response parser: {parser}")
    try:
        return strict_json(content), "plain_json"
    except ValueError:
        if parser == LEGACY_PARSER:
            raise

    # Scan complete outer containers, respecting quotes, escapes and nested values.
    # Never search inside a malformed/duplicate-key outer answer for a valid fragment.
    spans = []
    index = 0
    while index < len(content):
        if content[index] not in "{[":
            if content[index] in "}]":
                raise ValueError("Unexpected closing JSON delimiter")
            index += 1
            continue
        start, stack, quoted, escaped = index, [], False, False
        while index < len(content):
            char = content[index]
            if quoted:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    quoted = False
            elif char == '"':
                quoted = True
            elif char in "{[":
                stack.append(char)
            elif char in "}]":
                if not stack or stack.pop() != {"}": "{", "]": "["}[char]:
                    raise ValueError("Mismatched JSON container delimiters")
                if not stack:
                    index += 1
                    spans.append((start, index))
                    break
            index += 1
        else:
            raise ValueError("Incomplete JSON container; truncated answers are not repaired")
    if len(spans) != 1:
        raise ValueError("Expected exactly one unambiguous JSON object")
    start, end = spans[0]
    value = strict_json(content[start:end])
    if not isinstance(value, dict):
        raise ValueError("The extracted answer must be a JSON object")
    fenced = re.fullmatch(r"\s*```(?:json)?\s*", content[:start], re.IGNORECASE) and re.fullmatch(
        r"\s*```\s*", content[end:]
    )
    return value, "fenced_json" if fenced else "surrounding_text"
