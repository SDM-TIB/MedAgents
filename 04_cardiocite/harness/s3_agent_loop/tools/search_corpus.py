"""search_corpus: the frozen retrieval of step 2, behind a fixed call budget."""
from __future__ import annotations

from step3.s3_agent_loop.tools import ToolResult

NAME = "search_corpus"


def spec(ctx) -> dict:
    return {
        "name": NAME,
        "description": (
            "Search the guideline corpus. Returns the "
            f"{ctx.budget['search']['top_k']} best matching pages, best first, each with its page_id, document, "
            "page numbers, section and the beginning of its text. Use read_page to read a hit in full. "
            f"At most {ctx.budget['search']['calls']} searches are available for one question; "
            "each result states how many remain."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query in natural language or keywords."},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    }


def snippet(text: str, limit: int = 240) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[:limit].rstrip() + " ..."


def format_hits(ctx, hits) -> tuple[str, list[str], list[str]]:
    lines, page_ids, unknown = [], [], []
    for hit in hits:
        page = ctx.corpus.get_page(hit.page_id)
        if page is None:
            unknown.append(hit.page_id)
            continue
        page_ids.append(page.page_id)
        where = f"sheet {page.page_num}"
        if page.printed_page not in (None, ""):
            where += f", printed page {page.printed_page}"
        section = " > ".join(str(s) for s in page.section_path) if page.section_path else "-"
        lines.append(
            f"{len(page_ids)}. page_id: {page.page_id}\n"
            f"   document: {page.label()} | {where}\n"
            f"   section: {section}\n"
            f"   text: {snippet(page.content_md)}"
        )
    return "\n".join(lines), page_ids, unknown


def run(ctx, arguments: dict) -> ToolResult:
    query = arguments.get("query")
    if not isinstance(query, str) or not query.strip():
        return ToolResult("search_corpus needs a non-empty 'query' string.", status="error")
    limit = ctx.budget["search"]["calls"]
    if ctx.state.searches_used >= limit:
        ctx.trace("budget", kind="search", used=ctx.state.searches_used, limit=limit, exhausted=True)
        return ToolResult(
            f"Search budget exhausted ({limit} of {limit} searches used). No further search is possible. "
            "Continue with read_page on pages you already know, then give your final answer; "
            "abstain if the evidence found is insufficient.",
            status="refused", meta={"searches_used": ctx.state.searches_used, "search_limit": limit})
    # A call counts as soon as it is issued, whether or not retrieval succeeds.
    ctx.state.searches_used += 1
    used = ctx.state.searches_used
    ctx.trace("budget", kind="search", used=used, limit=limit, exhausted=used >= limit)
    k = ctx.budget["search"]["top_k"]
    try:
        hits = ctx.retrieval.search(query.strip(), k)
    except Exception as exc:  # RetrievalError and anything the subprocess layer raises
        return ToolResult(f"Search failed: {exc}\nSearches remaining: {limit - used} of {limit}.",
                          status="error", meta={"searches_used": used, "search_limit": limit})
    body, page_ids, unknown = format_hits(ctx, hits)
    ctx.state.search_log.append({"query": query.strip(), "page_ids": page_ids})
    head = f"{len(page_ids)} pages for query: {query.strip()}" if page_ids else f"No pages found for query: {query.strip()}"
    text = f"{head}\n\n{body}\n\nSearches remaining: {limit - used} of {limit}.".replace("\n\n\n", "\n\n")
    meta = {"query": query.strip(), "page_ids": page_ids, "scores": [h.score for h in hits if h.page_id in page_ids],
            "searches_used": used, "search_limit": limit}
    if unknown:
        meta["unknown_page_ids"] = unknown
    return ToolResult(text, meta=meta)
