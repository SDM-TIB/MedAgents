# S1 · Answer skills (historical P4)

> Run the study commands below from the prepared study directory. See the [reproduction guide](../../../docs/reproduce.md).

Two Agent Skills in the open format (one folder with a `SKILL.md`: frontmatter `name`, `description`, then the instructions). Both are byte-identical to the study.

| Path | Content |
|---|---|
| `writing-for-experts/SKILL.md` | wording for clinicians: precise terms, thresholds, class and level of evidence |
| `writing-for-patients/SKILL.md` | plain-language wording for patients |
| `skills.py` | discovery, staging into the workspace (`.agents/skills/<name>/`), measured loading (inotify on the staged files) and the audience → skill mapping |
| `audience_adapter.py` | the rewrite packet: frozen claims and cited pages of a finished stage 3 answer, the rewrite request per arm, the structural check of the result (one rewrite per claim, same status, order and page ids) and review flags for changed numbers and obligations |
| `check_compatibility.py` | checks that Codex, Qwen-Agent and Pi each discover both skills (needs the harness environment) |

The rewrite is started with `python -m step3.s2_answer_stages.render --source runs/RUN/responses.jsonl --skills off|auto|oracle`: `off` is the control without any skill, `auto` offers both skills and the model chooses, `oracle` offers only the matching one. Every arm receives the byte-identical packet.
