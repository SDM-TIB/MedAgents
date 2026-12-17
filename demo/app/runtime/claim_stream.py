"""Read only complete text/page pairs from the live answer, never tool or reasoning fields."""
import json
import re
from agent.harness import prompts

_HEADER = re.compile(r'^\s*(?:```(?:json)?\s*)?\{\s*"status"\s*:\s*"answered"\s*,\s*"claims"\s*:\s*\[\s*')
_PAIR = re.compile(r'\{\s*"text"\s*:\s*"(?:[^"\\]|\\.)*"\s*,\s*"pages"\s*:\s*\[(?:[^\]"\\]|"(?:[^"\\]|\\.)*")*\]\s*(?=\}|,\s*"evidence"\s*:)')

def prefix(text):
    """Stop at the first incomplete pair. The final strict parser remains authoritative."""
    header = _HEADER.match(text)
    if not header or len(text) > 65536:
        return []
    pos = header.end()
    claims = []
    decoder = json.JSONDecoder()
    while pair := _PAIR.match(text, pos):
        parsed = prompts.strict_final('{"status":"answered","claims":[' + pair.group() + '}]}')
        if parsed["status"] != "answered" or not parsed["claims"][0]["pages"]:
            break
        claims.extend(parsed["claims"])
        try:
            _, end = decoder.raw_decode(text, pos)
        except (ValueError, RecursionError):
            break
        separator = re.compile(r'\s*,\s*').match(text, end)
        if not separator:
            break
        pos = separator.end()
    return claims
