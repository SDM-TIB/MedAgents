"""read_page: OCR text of a page, its neighbours and, natively, its image or a zoom crop."""
from __future__ import annotations

import re
import shutil
from pathlib import Path

from step3.s3_agent_loop import images as imaging
from step3.s3_agent_loop.tools import ToolResult

NAME = "read_page"


def spec(ctx) -> dict:
    properties = {
        "page_id": {"type": "string", "description": "A page_id as returned by search_corpus or read_page."},
        "neighbors": {
            "type": "integer", "minimum": 0, "maximum": ctx.budget["read_page"]["max_neighbors"],
            "description": "Also return the text of this many pages before and after the page "
                           "(same document). Default 0.",
        },
    }
    description = (
        "Read one corpus page: document, page numbers, section, the validated OCR text (tables as HTML) "
        "and the page_ids of the previous and next page of the same document."
    )
    if ctx.images_enabled:
        properties["image"] = {
            "type": "boolean",
            "description": "Attach the original page image to the result. Default true.",
        }
        properties["crop"] = {
            "type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4,
            "description": "[x0, y0, x1, y1] in pixels of the original page image. Attaches this region "
                           "at higher magnification instead of the whole page (zoom).",
        }
        description += (
            " With images enabled the result also carries the original page image, or a zoom crop of it, "
            "so that tables, figures, colours, arrows and footnotes can be checked against the scan. "
            "The original image file is placed in the workspace under pages/ for use with the bash tool."
        )
    return {
        "name": NAME,
        "description": description,
        "parameters": {"type": "object", "properties": properties, "required": ["page_id"],
                       "additionalProperties": False},
    }


def safe_name(page_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", page_id)


def _regions(page, limit: int = 80) -> str:
    rows = []
    for region in page.layout[:limit]:
        if isinstance(region, dict) and region.get("box"):
            rows.append(f"- {region.get('type', 'region')}: {list(region['box'])}")
    for figure in page.figures:
        if isinstance(figure, dict) and figure.get("box"):
            caption = " ".join(str(figure.get("caption") or "").split())
            rows.append(f"- figure: {list(figure['box'])}" + (f" caption: {caption[:160]}" if caption else ""))
    return "\n".join(rows)


def run(ctx, arguments: dict) -> ToolResult:
    page_id = arguments.get("page_id")
    if not isinstance(page_id, str) or not page_id.strip():
        return ToolResult("read_page needs a 'page_id' string.", status="error")
    page = ctx.corpus.get_page(page_id.strip())
    if page is None:
        return ToolResult(f"Unknown page_id: {page_id!r}. Use a page_id returned by search_corpus or read_page.",
                          status="error")
    try:
        distance = int(arguments.get("neighbors") or 0)
    except (TypeError, ValueError):
        return ToolResult("'neighbors' must be an integer.", status="error")
    distance = max(0, min(ctx.budget["read_page"]["max_neighbors"], distance))

    near = ctx.corpus.neighbors(page, max(1, distance))
    parts = [page.header(),
             f"previous page_id: {near['before'][0] if near['before'] else '-'} | "
             f"next page_id: {near['after'][0] if near['after'] else '-'}"]
    meta: dict = {"page_id": page.page_id, "doc_id": page.doc_id, "image_sha256": page.image_sha256,
                  "neighbors_returned": []}
    delivered = []
    want_image = ctx.images_enabled and arguments.get("image", True) is not False
    crop = arguments.get("crop") if ctx.images_enabled else None
    if ctx.images_enabled:
        if page.image_path is None:
            parts.append("page image: not available for this page")
            meta["image_missing"] = True
        else:
            if page.width and page.height:
                parts.append(f"page image size: {page.width} x {page.height} px")
            regions = _regions(page)
            if regions:
                parts.append("regions [x0, y0, x1, y1] in page pixels:\n" + regions)
            workspace_copy = Path(ctx.workspace) / "pages" / f"{safe_name(page.page_id)}{page.image_path.suffix}"
            if not workspace_copy.exists():
                workspace_copy.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(page.image_path, workspace_copy)
            parts.append(f"workspace copy of the original image: pages/{workspace_copy.name}")
            if want_image or crop is not None:
                try:
                    item = imaging.prepare(
                        page.image_path, ctx.delivery_dir, ctx.budget["images"]["max_side_px"], box=crop,
                        kind="crop" if crop is not None else "page", source_sha256=page.image_sha256,
                        page_id=page.page_id, fmt=ctx.budget["images"]["format"])
                except imaging.ImageError as exc:
                    return ToolResult(f"read_page: {exc}", status="error")
                delivered.append(item)
                if crop is not None:
                    parts.append(f"attached: zoom crop {item.box} of the page, shown at {item.width} x {item.height} px")
                else:
                    parts.append(f"attached: page image, shown at {item.width} x {item.height} px"
                                 + (f" (scale {item.scale} of the original)" if item.scale < 1 else ""))
    parts.append("--- text ---\n" + (page.content_md.strip() or "[no text on this page]"))

    if distance:
        for label, ids in (("before", list(reversed(near["before"][:distance]))), ("after", near["after"][:distance])):
            for other_id in ids:
                other = ctx.corpus.get_page(other_id)
                if other is None:
                    continue
                meta["neighbors_returned"].append(other_id)
                parts.append(f"=== neighbouring page ({label}) ===\n{other.header()}\n--- text ---\n"
                             + (other.content_md.strip() or "[no text on this page]"))
    ctx.state.pages_read.append(page.page_id)
    return ToolResult("\n".join(parts), images=delivered, meta=meta)
