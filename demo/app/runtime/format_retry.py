"""One local, syntax-only correction pass for the web demo."""
import re
from agent.harness import prompts
from passages import without_passages

# Skip every quoted string verbatim, including escaped quotes and brackets.
# Outside strings the only permitted edit is deleting a dangling comma.
_TOKENS = re.compile(r'"(?:[^"\\]|\\.)*"|,(?=\s*[}\]])')


def reformat(draft):
    text = prompts.strip_fence(draft)[0]
    if not text.startswith("{") or len(text) > 24000:
        return None
    fixed = _TOKENS.sub(lambda match: "" if match[0] == "," else match[0], text)
    if fixed == text or fixed.count('"') != text.count('"'):
        return None
    # Keep duplicate-key detection and the strict answer contract. A failed
    # repair never changes an abstention or fabricates a missing page.
    strict, _ = without_passages(fixed)
    if prompts.strict_final(strict)["parse_status"] != "ok":
        return None
    return fixed
