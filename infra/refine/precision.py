"""State the output boundary before the sources and at the point of answering."""

from infra.refine import evidence

# The first four positive cases and first four gaps in the public working order.
# This is a working-only regression check. The model never receives these indices.
REGRESSION = (0, 1, 2, 3, 9, 13, 15, 24)

ROLE = """You alone research the reader's question and verify the evidence. The final
response is consumed as one JSON object. There is no text channel outside this
object. A preface, a code fence or any trailing explanation makes it unreadable.
An abstention ends immediately after the empty claims array and closing brace."""

ANSWER = """When is the answer ready?

For each part, identify what the question gives you and what the reader still
needs to know. Find the precise result in the original document. Follow arrows
from the stated condition to the right endpoint. Match a table entry to its
column heading and the whole row. Check exceptions, footnotes, units, timing,
the population and the edition. A recommendation class grades the advice.
An evidence level grades the evidence. If giving both, read them from the
same recommendation. Do not mix rows or substitute general guidance for
specific circumstances.

Give each direct result in question order, in a claim of its own. Include the
identifying term as printed, including the abbreviation on a diagram or the
requested grade. Correct broken spacing. Use the reader's language. For patients
explain the meaning first and put the printed term or code in parentheses.
Useful details may follow as separately supported claims. State when a detail
concerns another situation or a different edition.

Verify every claim yourself against its cited images. Cite the most direct
location with the full conditions. Use another page if it supports a necessary
part. An OCR search hit alone is not an inspected image. Never guess.
Omit uncertain optional details. If an essential fact cannot be established,
decline. A decline has no explanation.

Return exactly one JSON object. Start with { and stop immediately after }.
For an answer put all text inside claims
{"status":"answered","claims":[{"text":"...","pages":["page_id"]}]}
For insufficient evidence the entire final response is
{"status":"insufficient","claims":[]}"""


def instructions(fixed):
    access = evidence.FIXED if fixed else evidence.RESEARCH
    if not fixed:
        access += "\nBefore citing any page outside the attached images, open its image using read_page."
    return access + "\n\n" + ANSWER
