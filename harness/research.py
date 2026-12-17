"""Isolated S3 questions using the frozen image index and native Qwen-Agent."""

from copy import copy
from passages import match_passage, with_passages, without_passages
import json, os, socket, tempfile, uuid
from pathlib import Path
from agent.harness import config, loop, images, prompts
from agent.harness.retrieval import parse_ranking
from agent_prompt import SYSTEM, INSTRUCTION
from guideline_policy import GuidelineView, verified
from measured import initial_prompt

SOCKET = "/search/search.sock"


class Channel:
    def __init__(self):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.settimeout(390)
        self.sock.connect(SOCKET)
        self.stream = self.sock.makefile("rb")
        if self.stream.readline(64) != b"READY\n":
            self.close()
            raise ConnectionError("search_unavailable")
        self.sock.settimeout(120)

    def search(self, query, k):
        self.sock.sendall(json.dumps(dict(query=query, k=k)).encode() + b"\n")
        line = self.stream.readline(65537)
        if not line.endswith(b"\n"):
            raise ConnectionError("search_failed")
        return parse_ranking(line.decode())[:k]

    def close(self):
        self.stream.close()
        self.sock.close()


class Research(loop.QuestionRun):
    history = ()

    def _retrieve_once(self):
        # Give short follow-ups their topic without embedding earlier model answers.
        original = self.q
        topic = next((t.get("topic",t["question"]) for t in reversed(self.history)
                      if t.get("topic",t["question"])), "")
        if topic and len(original["question"]) < 160:
            self.q = dict(original, question=original["question"] + " " + topic[:240])
        try:
            return super()._retrieve_once()
        finally:
            self.q = original

    def _compose(self, budget):
        self.retrieval = Channel()
        self.service.ctx.retrieval = self.retrieval
        self.service.ctx.corpus = GuidelineView(self.corpus)
        self.service.ctx.progress = self.progress
        self.progress("search")
        pages = self._retrieve_once()
        if not pages:
            self.provided_pages = []
        attached = [
            images.prepare(
                p.image_path,
                self.delivery_dir,
                budget["images"]["max_side_px"],
                source_sha256=p.image_sha256,
                page_id=p.page_id,
                fmt="png",
            )
            for p in pages[:3]
        ]
        # Remove the offline harness reader annotation before adding any user text.
        prompt = initial_prompt("__QUESTION__", self.audience, budget, pages, attached)
        prompt = prompt.replace(prompts.reader_line(self.audience), INSTRUCTION, 1)
        prompt = prompt.replace(
            "shell and Python in an isolated workspace (crop or enhance page images and attach the result to look at it).",
            "read the selected writing skill with cat only.",
            1,
        )
        prompt = with_passages(prompt)
        if getattr(self, "video", False):
            prompt += (
                "\nYour answer will be spoken aloud. Each claim replaces the previous screen "
                "with its own cited pages and excerpts. Choose the order of the explanations "
                "and group references by the point they support. Use one short spoken step per "
                "claim, keep essential qualifiers together and cite exact passages. Where useful, "
                "select a complete table with its header. Avoid relying on gestures or page numbers "
                "in the spoken text. In a page evidence entry you may optionally set "
                ' "focus": {"label":"Figure 2"} for a whole figure or '
                ' "focus": {"label":"Table 3","column":2} for the second column from the left. '
                "Use the exact caption label on that page only. Omit column to show a whole table. "
                "Never guess an index. For a text highlight use quote alone, copying the entire relevant "
                "span verbatim. Each spoken claim can select a different focus on the same page."
            )
        current = self.q["question"]
        prompt = prompt.replace("__QUESTION__", current, 1)
        if not pages:
            prompt += "\nNo initial guideline page matched. For in-scope questions use search_corpus and read_page before answering."
        self.progress("reading")
        return prompt, attached

    def _finish(self, record, result, exit_code, timed_out):
        projected = copy(result)
        self.presentation = {}
        projected.final_text, self.notes = without_passages(result.final_text or "", presentation=self.presentation)
        if (not timed_out and not result.error and exit_code in (None, 0)
                and projected.final_text and prompts.strict_final(projected.final_text)["parse_status"] == "unparsed"):
            from format_retry import reformat
            self.progress("formatting")
            fixed = reformat(result.final_text)
            if fixed:
                projected.final_text, self.notes = without_passages(fixed, presentation=self.presentation)
        super()._finish(record, projected, exit_code, timed_out)

    def publish(self, claims):
        opened = set(self.provided_pages) | set(self.service.ctx.state.pages_read)
        if not verified(dict(status="answered", claims=claims, pages_unknown=[], pages_unseen=[]), opened):
            return
        sources = {}
        for claim in claims:
            for pid in claim["pages"]:
                if pid in sources:
                    continue
                page = GuidelineView(self.corpus).get_page(pid)
                if page is None:
                    return
                sources[pid] = dict(title=page.title or page.family_label or page.doc_id,
                                    year=page.year, issuer=page.issuer,
                                    printed=page.printed_page, sheet=page.page_num)
        self.progress(dict(status="writing", claims=claims, sources=sources))

    def _run_process(self, adapter, launch):
        request = json.loads(launch.stdin)
        request["history"] = self.history
        if adapter is not None and not getattr(self, "video", False):
            request["live_claims"] = True
            adapter.publish = self.publish
        request["system_suffix"] = SYSTEM + "\n\n" + request["system_suffix"]
        launch.stdin = json.dumps(request)
        return super()._run_process(adapter, launch)


def answer(question, progress, history=(), video=False):
    model = config.load_model("compatible")
    if config.endpoint(model)["base_url"].rstrip("/") == "https://openrouter.ai/api/v1":
        model["qwen_agent"]["generate_cfg"]["extra_body"] = {"provider": {"sort": "throughput"}}
    with tempfile.TemporaryDirectory() as work:
        key = uuid.uuid4().hex
        spec = loop.RunSpec(
            run_id=key,
            run_dir=Path(work),
            stage="s3",
            model=model,
            budget=config.load_budget(),
            skills_mode="auto",
            skills_dir=config.REPO_ROOT / ".agents/skills",
            corpus_path=config.DEFAULT_CORPUS,
            retrieval_cmd="false",
            seed=20261213,
        )
        runner = Research(
            spec, dict(question_id=key, question=question, audience="expert")
        )
        runner.video = video
        runner.progress = progress
        runner.history = history
        row = runner.execute()
        if row["status"] == "error":
            print("Research failed", row["error_type"], flush=True)
            return dict(
                status="error",
                reason="format" if row["error_type"] == "format" else "service",
            )
        # Search snippets never qualify. Full initial text and explicit page reads do.
        progress("verifying")
        opened = set(runner.provided_pages) | set(runner.service.ctx.state.pages_read)
        if not verified(row, opened):
            return dict(status="error", reason="citation")
        corpus = loop.Corpus(config.DEFAULT_CORPUS, repo_root=config.REPO_ROOT)
        sources = {}
        try:
            texts = {}
            for i, c in enumerate(row["claims"]):
                c["passages"] = {}
                for pid in c["pages"]:
                    if pid not in texts:
                        p = GuidelineView(corpus).get_page(pid)
                        if p is None:
                            return dict(status="error", reason="citation")
                        texts[pid] = p.content_md or ""
                    note = match_passage(texts[pid], pid, runner.notes[i])
                    if note:
                        c["passages"][pid] = note
                    if video and isinstance(runner.notes[i], list):
                        targets = [n.get("focus") for n in runner.notes[i]
                                   if isinstance(n, dict) and n.get("page_id")==pid]
                        target = targets[0] if len(targets)==1 else None
                        if isinstance(target, dict) and isinstance(target.get("label"), str):
                            c.setdefault("focus", {})[pid] = dict(
                                label=target["label"].strip()[:60],
                                column=target.get("column") if type(target.get("column")) is int else None)
                    if pid in sources:
                        continue
                    sources[pid] = dict(
                        title=p.title or p.family_label or p.doc_id,
                        year=p.year,
                        issuer=p.issuer,
                        printed=p.printed_page,
                        sheet=p.page_num,
                        section=p.section_path,
                        initial=pid in runner.provided_pages,
                    )
        finally:
            corpus.close()
        return dict(
            status=row["status"],
            claims=row["claims"],
            sources=sources,
            seconds=round(row["elapsed_seconds"], 1),
            skills=row["skills_loaded"],
            visual=(runner.presentation.get("visual") if row["status"] == "answered"
                    and row["skills_loaded"] == ["writing-for-patients"] else None),
            searches=row["searches_used"],
            images=row["prompt_images"] + row["images_delivered"],
        )
