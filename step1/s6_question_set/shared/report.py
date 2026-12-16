"""S6 · Shared · Write build/questions/REPORT.md from a finished run (numbers only from run artefacts).

"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib

from step1.s6_question_set.shared import common as C


def table(rows: list[list], head: list[str]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    run = pathlib.Path(a.run_dir).resolve()
    m = json.loads((run / "manifest.json").read_text())
    st = m["stages"]
    cands = C.read_jsonl(run / "09_assemble" / "candidates.jsonl")
    rej = C.read_jsonl(run / "09_assemble" / "rejected.jsonl")
    audit = C.read_jsonl(run / "01_audit" / "audit.jsonl")
    ans = C.read_jsonl(run / "07_closed_book" / "answers_graded.jsonl")
    items = {i["qid"]: i for p in ("02_tasks", "03_multihop", "04_gaps") for i in C.read_jsonl(run / p / "items.jsonl")}
    timings = C.read_jsonl(run / "timings.jsonl")
    L: list[str] = []
    w = L.append
    w("# Question candidates · run report\n")
    w(f"Run `{m['run_id']}` · protocol {m['protocol']} · started {m['started']} · ended {m.get('ended')} · {m.get('seconds_total')} s")
    w(f"\nCommit `{m['git']['commit'][:12]}` (working tree dirty: {m['git']['dirty']}; the construct code is untracked, its file hashes are in the manifest) · seed {m['config']['seed']} · no cost tracking\n")
    w("All figures below are measurements on this run's artefacts unless marked otherwise. A candidate is a KG-derived hypothesis until it is confirmed on the original page image.\n")

    w("## 1 Models\n")
    rows = []
    roles = {m["config"]["verbalizer"]["id"]: "verbalizer", m["config"]["judge"]["id"]: "answer judge"}
    roles.update({x["id"]: "closed book" for x in m["config"]["closed_book"]})
    for mid, role in roles.items():
        meta = m["models"][mid]
        rows.append([role, f"`{mid}`", f"`{meta['canonical_slug']}`", f"`{meta['hugging_face_id']}`", meta.get("is_open_weight")])
    w(table(rows, ["Role", "Requested id", "Dated canonical slug", "Hugging Face id", "Open weight"]))
    prov = collections.Counter()
    for stage in ("05_verbalize", "07_closed_book", "08_judge"):
        for r in C.read_jsonl(run / stage / "raw.jsonl"):
            if r.get("ok"):
                prov[(r["request"]["model"], (r["response"] or {}).get("provider"))] += 1
    w("\nServing providers seen (successful requests): " + "; ".join(f"{k[0]} via {k[1]}: {v}" for k, v in sorted(prov.items())) + "\n")

    w("## 2 Resolution audit of the 188 resolved BRINK candidates\n")
    au = st["audit"]
    w(table([[k, v] for k, v in au["verdicts"].items()], ["Verdict", "n"]))
    w("\nHard failures: " + (", ".join(f"{k} {v}" for k, v in au["fails"].items()) or "none"))
    w("\n" + table(sorted(au["flags"].items(), key=lambda x: -x[1]), ["Flag", "n"]))
    w(f"\n- Grounding triples checked against the step-3 graph: {au['grounding_atoms']}.")
    w(f"- Declared hops against distinct statements in the grounding: {au['declared_hops_vs_statements']}.")
    w(f"- Rule kinds: {au['rule_kinds']}.")
    w(f"- Statement found in the OCR of its KG page with 5-gram recall >= 0.9: {au['ocr_support_ge_0.9']} of {au['n']}.")
    w(f"- Grade questions, grade cell in the OCR table row: {au['ocr_row_grade']} (None = no row or no grade cell found).")
    w(f"- Task types before exclusion: {au['task_types']}; documents: {au['documents']}.\n")

    w("## 3 Funnel\n")
    t, v, cb, asm = st["tasks"], st["verbalize"], st["closed_book"], st["assemble"]
    w(table([["Resolved BRINK candidates", au["n"]], ["BRINK items after audit and task derivation", t["items"]],
             ["Multi-hop seeds from the full graph", sum(st["multihop"]["items"].values())],
             ["Gap seeds from the full corpus", sum(st["gaps"]["items"].values())],
             ["Items sent to the verbalizer", v["items"]], ["Accepted by verbalizer and structural checks", v["viable"]],
             ["Passed the source-free filter (after one repair round)", v["source_filter_pass"]],
             ["Closed-book questions (two variants per item)", cb["questions"]],
             ["Removed: all three models correct on the expert variant", cb["trivial_3of3"]],
             ["**Candidates written**", f"**{asm['candidates']}**"]], ["Step", "n"]))
    w("\nExclusions before the LLM stages: " + ", ".join(f"{k} {n}" for k, n in t["exclusion_reasons"].items()))
    w("\nRejections by stage: " + ", ".join(f"{k} {n}" for k, n in asm["rejected_by_stage"].items()))
    vr = collections.Counter()
    for r in rej:
        if r["stage"] == "verbalize":
            vr[r["reasons"][0].split(":")[0]] += 1
    w("\nVerbalizer-stage reasons: " + (", ".join(f"{k} {n}" for k, n in vr.items()) or "none"))
    w("\nSource-filter hard violations (all rounds): " + (", ".join(f"{k} {n}" for k, n in v["hard_violations"].items()) or "none"))
    w("\n### Candidates by type\n")
    by = collections.Counter(c["task_type"] for c in cands)
    sent = collections.Counter(i["task_type"] for i in items.values())
    w(table([[k, sent[k], by.get(k, 0)] for k in sent], ["Task type", "Items", "Candidates"]))
    w(f"\nDocuments covered by candidates: {asm['documents']}. Candidates by origin: {asm['by_origin']}.\n")

    w("## 4 Closed-book results\n")
    acc = collections.defaultdict(lambda: [0, 0])
    for x in ans:
        if x.get("correct") is not None:
            for key in ((x["model"], x["variant"], "all"), (x["model"], x["variant"], items[x["qid"]]["task_type"])):
                acc[key][0] += x["correct"]
                acc[key][1] += 1
    types = ["all"] + sorted({k[2] for k in acc} - {"all"})
    rows = []
    for mid in [x["id"] for x in m["config"]["closed_book"]]:
        for var in ("expert", "patient"):
            rows.append([mid, var] + [f"{acc[(mid, var, t)][0]}/{acc[(mid, var, t)][1]}" for t in types])
    w("Correct / graded, per model, variant and task type:\n")
    w(table(rows, ["Model", "Variant"] + types))
    w(f"\nNumber of models correct on the expert variant, per question: {cb['n_correct_expert_hist']}.")
    w(f"Requests sent: closed book {cb['requests_sent']}, judge {cb['judge_requests_sent']}. Answers without usable content: {cb['answers_failed']}. Ungraded answers: {cb['ungraded']}.")
    gb = collections.Counter(x.get("graded_by", "").split(":")[0] for x in ans)
    w(f"Grading method: {dict(gb)}.\n")

    w("## 5 Timings, aborts\n")
    w(table([[x["stage"], x["seconds"], x["aborted"]] for x in timings], ["Stage", "Seconds", "Aborted"]))
    w(f"\nAborts recorded: {m['aborts'] or 'none'}. Verbalizer requests: {v['requests_sent']} ({v['repair_attempts']} repair attempts).")
    bad = collections.Counter()
    for stage in ("05_verbalize", "07_closed_book", "08_judge"):
        for r in C.read_jsonl(run / stage / "raw.jsonl"):
            if not r.get("ok"):
                fin = None
                try:
                    fin = r["response"]["choices"][0].get("finish_reason")
                except Exception:
                    pass
                bad[(stage, r.get("status"), fin or r.get("error"))] += 1
    w("Unsuccessful attempts (each was retried within the fixed limits): " + ("; ".join(f"{k}: {n}" for k, n in bad.items()) or "none") + "\n")

    w("## 6 Flags on the candidates\n")
    fl = collections.Counter(f for c in cands for f in c["flags"])
    w(table(sorted(fl.items(), key=lambda x: -x[1]), ["Flag", "n"]))
    sf = collections.Counter(f.split("_run_")[0] if "verbatim_run" in f else f for c in cands for f in c["source_filter"]["expert_soft"] + c["source_filter"]["patient_soft"])
    w("\nSoft source-filter flags: " + (", ".join(f"{k} {n}" for k, n in sf.items()) or "none") + "\n")

    w("## 7 Output files\n")
    for name, h in (m.get("outputs_sha256") or {}).items():
        w(f"- `{name}` sha256 `{h}`")
    w(f"\nRun directory: `runs/{m['run_id']}/` (manifest, timings, raw requests and responses per stage).\n")
    out = pathlib.Path(a.out) if a.out else pathlib.Path(m["out_dir"]) / "REPORT.md"
    if out.exists():
        out.rename(out.with_name(f"REPORT.superseded-{C.utcnow().replace(':', '')}.md"))
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
