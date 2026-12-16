"""The three shared tools, the tool service and its MCP front end."""
import base64
import json
import subprocess
import sys

from step3.s3_agent_loop import config
from step3.s3_agent_loop.tools.service import ToolContext, ToolServer, ToolService
from step3.s4_native_harness.adapters.base import MCP_SERVER_SCRIPT
from step4.s1_skills import skills


def test_search_budget_is_enforced_and_logged(toolbox, budget):
    budget["search"]["calls"] = 3
    box = toolbox(budget=budget)
    results = [box.service.call("search_corpus", {"query": f"Zephyr score high tier {i}"}) for i in range(5)]
    assert [r.status for r in results] == ["ok", "ok", "ok", "refused", "refused"]
    assert "Searches remaining: 0 of 3" in results[2].text and "budget exhausted" in results[3].text
    assert len(results[0].meta["page_ids"]) <= budget["search"]["top_k"]
    assert box.service.summary()["searches_used"] == 3
    budgets = [e for e in box.events() if e["type"] == "budget"]
    assert [e["used"] for e in budgets] == [1, 2, 3, 3, 3] and [e["exhausted"] for e in budgets] == [False, False, True, True, True]


def test_failed_search_still_counts(toolbox, budget, fixture):
    from step3.s3_agent_loop.retrieval import RetrievalClient
    box = toolbox()
    box.ctx.retrieval = RetrievalClient(f"{sys.executable} -c 'import sys; sys.exit(2)'", timeout_s=10)
    result = box.service.call("search_corpus", {"query": "x"})
    assert result.status == "error" and box.service.summary()["searches_used"] == 1
    assert box.service.call("search_corpus", {"query": " "}).status == "error"
    assert box.service.summary()["searches_used"] == 1, "an invalid call uses no budget"


def test_search_result_lists_page_ids_from_the_external_program(toolbox, fixture):
    box = toolbox()
    result = box.service.call("search_corpus", {"query": "Amber tier review interval"})
    known = {p for ids in fixture["page_ids"].values() for p in ids}
    assert result.meta["page_ids"] and set(result.meta["page_ids"]) <= known
    assert all(pid in result.text for pid in result.meta["page_ids"])
    assert not result.images, "search returns text only"


def test_read_page_text_image_crop_and_neighbours(toolbox, fixture):
    box = toolbox()
    pages = fixture["page_ids"]["guideline"]
    full = box.service.call("read_page", {"page_id": pages[2], "neighbors": 5})
    assert full.status == "ok" and len(full.images) == 1 and full.images[0].kind == "page"
    assert full.meta["neighbors_returned"] and len(full.meta["neighbors_returned"]) <= 4
    assert "47 days" not in full.text and "KESTREL" not in full.text, "the image-only facts are not in the OCR text"
    crop = box.service.call("read_page", {"page_id": pages[2], "crop": [120, 1640, 1120, 1700]})
    assert crop.images[0].kind == "crop" and crop.images[0].box == [120, 1640, 1120, 1700]
    assert crop.images[0].source_sha256 == crop.meta["image_sha256"]
    assert list((box.workspace / "pages").iterdir()), "the original image is available to bash"
    text_only = box.service.call("read_page", {"page_id": pages[0], "image": False})
    assert not text_only.images
    assert box.service.call("read_page", {"page_id": "nope:0001"}).status == "error"
    assert box.service.call("read_page", {"page_id": pages[2], "crop": [1, 1, 2, 2]}).status == "error"
    assert box.service.summary()["images_delivered"] == 2


def test_images_off_delivers_no_image_anywhere(toolbox, fixture):
    box = toolbox(images=False)
    page_id = fixture["page_ids"]["guideline"][2]
    result = box.service.call("read_page", {"page_id": page_id, "crop": [120, 420, 1120, 760]})
    assert result.status == "ok" and not result.images and not (box.workspace / "pages").exists()
    assert "image" not in json.dumps(box.service.specs()[1]["parameters"]["properties"]).lower() or \
        "crop" not in box.service.specs()[1]["parameters"]["properties"]
    drawn = box.service.call("bash", {"command": "python -c \"from PIL import Image; Image.new('RGB',(40,40)).save('a.png')\"",
                                      "attach_images": ["a.png"]})
    assert not drawn.images and "ignored" in drawn.text
    assert box.service.summary()["images_delivered"] == 0


def test_bash_attaches_workspace_images_only(toolbox):
    box = toolbox()
    result = box.service.call("bash", {
        "command": "python -c \"from PIL import Image; Image.new('RGB',(64,48),'red').save('a.png')\"; echo hi > t.txt",
        "attach_images": ["a.png", "t.txt", "/etc/hostname", "../x.png", "missing.png"]})
    assert result.status == "ok" and len(result.images) == 1 and result.images[0].width == 64
    assert result.text.count("not attached") == 3 and "only the first 4" in result.text
    slow = box.service.call("bash", {"command": "sleep 30", "timeout_s": 1})
    assert slow.status == "error" and slow.meta["timed_out"]
    assert box.service.call("bash", {"command": ""}).status == "error"


def test_disabled_and_malformed_calls(toolbox):
    box = toolbox(tools=("search_corpus",))
    assert [s["name"] for s in box.service.specs()] == ["search_corpus"]
    assert box.service.call("bash", {"command": "id"}).status == "refused"
    assert box.service.call("search_corpus", "not json").status == "error"
    assert box.service.call("search_corpus", '{"query": "Lumen"}').status == "ok"
    for spec in box.service.specs():
        assert spec["parameters"]["type"] == "object" and set(spec["parameters"]["required"]) <= set(spec["parameters"]["properties"])


def test_skill_loading_is_measured(toolbox, tmp):
    workspace = tmp / "workspace"
    workspace.mkdir()
    staged = skills.stage(skills.select_for_mode("auto", skills.discover(config.SKILLS_DIR)), workspace)
    watcher = skills.SkillAccessWatcher(staged)
    box = toolbox(watcher=watcher)
    staged[0].file.read_text()                       # an access outside a command is not counted
    assert box.service.call("bash", {"command": "ls .agents/skills"}).meta.get("skill_access") in (None, [])
    assert box.service.summary()["skills_loaded"] == []
    box.service.call("bash", {"command": "cat .agents/skills/writing-for-patients/SKILL.md"})
    assert box.service.summary()["skills_loaded"] == ["writing-for-patients"]
    box.service.call("bash", {"command": "cat .agents/skills/writing-for-experts/SKILL.md > /dev/null"})
    assert box.service.summary()["skills_loaded"] == ["writing-for-patients", "writing-for-experts"]
    loaded = [e for e in box.events() if e["type"] == "skill_loaded"]
    assert {e["skill"] for e in loaded} == set(skills.AUDIENCE_SKILL.values()) and all(e["via"] == "bash" for e in loaded)
    watcher.close()


def test_render_has_only_a_literal_file_reader(tmp, budget):
    workspace = tmp / "workspace"
    workspace.mkdir()
    staged = skills.stage(skills.select_for_mode("auto", skills.discover(config.SKILLS_DIR)), workspace)

    def service(packages):
        return ToolService(ToolContext(
            corpus=None, retrieval=None, sandbox=None, workspace=workspace, delivery_dir=tmp,
            budget=budget, images_enabled=True, tracer=None, render_skills=packages,
        ))

    control, candidate = service([]), service(staged)
    assert not control.specs()
    command = "cat .agents/skills/writing-for-experts/SKILL.md"
    assert control.call("bash", {"command": command}).status == "refused"
    assert [s["name"] for s in candidate.specs()] == ["bash"]
    assert candidate.call("read_page", {"page_id": "p1"}).status == "refused"
    assert candidate.call("search_corpus", {"query": "blue"}).status == "refused"
    for blocked in (
        "cat /etc/hostname", "cat ../SKILL.md", "cat .agents/skills/*/SKILL.md",
        command + " > copy", command + "; echo hello", command + " | head", "python -c 'print(1)'",
    ):
        assert candidate.call("bash", {"command": blocked}).status == "refused"
    assert candidate.call("bash", {"command": command, "attach_images": []}).status == "refused"
    assert not candidate.summary()["skills_loaded"] and not (workspace / "copy").exists()
    assert candidate.call("bash", {"command": command}).text == staged[0].file.read_text()
    assert candidate.summary()["skills_loaded"] == ["writing-for-experts"]
    staged[1].file.write_text("changed")
    assert candidate.call("bash", {"command": f"cat {staged[1].file}"}).status == "error"
    staged[1].file.unlink()
    staged[1].file.symlink_to(staged[0].file)
    assert candidate.call("bash", {"command": f"cat {staged[1].file}"}).status == "refused"
    assert candidate.summary()["skills_loaded"] == ["writing-for-experts"]


def test_mcp_front_end_speaks_the_protocol(toolbox, fixture, tmp):
    import tempfile
    box = toolbox()
    socket_dir = tempfile.mkdtemp(prefix="cc-test-", dir="/tmp")
    server = ToolServer(box.service, f"{socket_dir}/tools.sock").start()
    page_id = fixture["page_ids"]["guideline"][2]
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18", "capabilities": {}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "read_page", "arguments": {"page_id": page_id}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "write_file", "arguments": {}}},
        {"jsonrpc": "2.0", "id": 5, "method": "sampling/createMessage"},
    ]
    try:
        proc = subprocess.run([sys.executable, str(MCP_SERVER_SCRIPT), "--socket", server.socket_path],
                              input="".join(json.dumps(r) + "\n" for r in requests) + "not json\n",
                              capture_output=True, text=True, timeout=60, env={"PATH": "/usr/bin"})
    finally:
        server.stop()
    replies = {r["id"]: r for r in map(json.loads, proc.stdout.splitlines())}
    assert replies[1]["result"]["protocolVersion"] == "2025-06-18" and replies[1]["result"]["serverInfo"]["name"] == "cardiocite"
    assert [t["name"] for t in replies[2]["result"]["tools"]] == ["search_corpus", "read_page", "bash"]
    assert all(t["inputSchema"]["type"] == "object" for t in replies[2]["result"]["tools"])
    kinds = [c["type"] for c in replies[3]["result"]["content"]]
    assert kinds == ["text", "image"] and replies[3]["result"]["isError"] is False
    image = replies[3]["result"]["content"][1]
    assert image["mimeType"] == "image/png" and base64.b64decode(image["data"])[:8] == b"\x89PNG\r\n\x1a\n"
    assert replies[4]["result"]["isError"] is True
    assert replies[5]["error"]["code"] == -32601 and replies[None]["error"]["code"] == -32700
    client_names = {e["client"] for e in box.events() if e["type"] == "tool_call"}
    assert client_names == {"mcp"}
