import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { Conversation, ConversationContent } from "./elements/conversation";
import { Message, MessageContent } from "./elements/message";
import { Tool, ToolHeader, ToolContent } from "./elements/tool";
import {
  ArrowUp,
  ArrowUpRight,
  PanelLeft,
  SquarePen,
  Search,
  Trash2,
  BookOpen,
  FileText,
  Check,
  Copy,
  Power,
  LoaderCircle,
  HeartPulse,
  Activity,
  Stethoscope,
  MessageCircle,
  ChevronDown,
  X,
} from "lucide-react";
import { api, view, meta } from "./viewer";
import "./chat.css";

const byId = (id) => document.getElementById(id);
const delay = (ms) => new Promise((r) => setTimeout(r, ms));
const id = () => crypto.randomUUID();
const empty = () => ({ id: id(), turns: [], draft: "" });
const pending = {
  starting: "Starting research",
  search: "Searching guidelines",
  reading: "Checking the evidence",
  loading: "Preparing guideline search",
};
const errors = {
  429: "Too many requests. Please try again later.",
  401: "Session expired. Reload to reconnect.",
  citation: "A source could not be verified.",
  format: "The answer was incomplete.",
  startup: "The agent could not start. Please try again.",
  service: "The search was interrupted. Please try again.",
};
const examples = [
  "What does a Class I recommendation mean?",
  "How is HFpEF diagnosed?",
  "What role does exercise play after a heart attack?",
];
const storage = "cardiocite.threads.1";
function restore() {
  try {
    const snapshot = JSON.parse(sessionStorage.getItem(storage));
    if (Date.now() - snapshot.at < 3600000 && snapshot.chats.length) {
      for (const c of snapshot.chats)
        for (const t of c.turns)
          if (pending[t.r.status]) t.r = { status: "error", reason: "service" };
      return snapshot.chats;
    }
  } catch {}
  return [empty()];
}
function Tools({ r }) {
  const rows = r.activity || [];
  if (!rows.length) return null;
  const live = !!pending[r.status];
  return (
    <details className="researchLog" key={live ? "live" : "done"} open={live}>
      <summary>
        <Activity size={15} /> Research steps <span>{rows.length}</span>
        <ChevronDown size={15} />
      </summary>
      <div>
        {rows.map((a, i) => {
          const skill = a.tool === "skill",
            search = a.tool === "search_corpus";
          const label = skill
            ? "Loaded " +
              (a.name === "writing-for-experts" ? "clinician" : "patient") +
              " writing skill"
            : search
              ? "Searched guidelines · " +
                a.hits +
                (a.hits === 1 ? " match" : " matches")
              : a.image
                ? "Opened page image"
                : "Read page text";
          return (
            <Tool key={i} className="toolRow">
              <ToolHeader
                type="dynamic-tool"
                toolName={a.tool}
                title={label}
                state="output-available"
                className="toolTop"
              />
              <ToolContent className="toolBody">
                <code>{skill ? "bash · " + a.name + "/SKILL.md" : a.tool}</code>
                {skill
                  ? "The agent opened writing instructions for this audience."
                  : search
                    ? "The search returned ranked pages for inspection."
                    : a.image
                      ? "The agent inspected the original page image."
                      : "The agent retrieved text from a guideline page."}
              </ToolContent>
            </Tool>
          );
        })}
      </div>
    </details>
  );
}
function Reply({ turn, retry }) {
  const { r, q } = turn,
    [copied, setCopied] = useState(false);
  const ids = Object.keys(r.sources || {});
  async function copy() {
    const text = r.claims
      .map(
        (c) =>
          c.text +
          " " +
          c.pages.map((p) => "[" + (ids.indexOf(p) + 1) + "]").join(" "),
      )
      .join("\n\n");
    try {
      await navigator.clipboard.writeText(
        text +
          "\n\n" +
          ids
            .map(
              (p, i) =>
                i + 1 + ". " + r.sources[p].title + " · " + meta(r.sources[p]),
            )
            .join("\n"),
      );
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      setCopied("failed");
    }
  }
  return (
    <div className="pair">
      <Message from="user">
        <MessageContent className="bubble">{q}</MessageContent>
      </Message>
      <Message from="assistant">
        <MessageContent className="response">
          <div className="identity">
            <img width="25" height="25" src="/mark.svg" alt="" />
            CardioCite
          </div>
          <Tools r={r} />
          {pending[r.status] ? (
            <div className="working" role="status">
              <LoaderCircle size={16} className="spin" />
              {pending[r.status]}…
            </div>
          ) : r.status !== "answered" ? (
            <div className="issueText">
              {r.status === "insufficient"
                ? "The available guidelines do not provide enough evidence to answer this question."
                : errors[r.reason] || errors.service}{" "}
              <button onClick={() => retry(q)}>Edit question</button>
            </div>
          ) : (
            <>
              {r.claims.map((c, i) => (
                <div className="statement" key={i}>
                  <button
                    className="prose"
                    title="See the supporting passage"
                    onClick={() => {
                      if (!getSelection()?.toString())
                        view(
                          turn,
                          c.pages.find((p) => c.passages?.[p]) || c.pages[0],
                          c,
                        );
                    }}
                  >
                    {c.text}
                  </button>
                  {[...new Set(c.pages)].map((p) => (
                    <button
                      className="cite"
                      key={p}
                      title={r.sources[p].title}
                      aria-label={"Open source " + (ids.indexOf(p) + 1)}
                      onClick={() => view(turn, p, c)}
                    >
                      {ids.indexOf(p) + 1}
                    </button>
                  ))}
                </div>
              ))}
              <div className="replyActions">
                <details className="evidenceList">
                  <summary>
                    <BookOpen size={16} />
                    {ids.length} {ids.length === 1 ? "source" : "sources"}
                    <ChevronDown size={14} />
                  </summary>
                  {ids.map((pid, i) => (
                    <button
                      key={pid}
                      onClick={() =>
                        view(
                          turn,
                          pid,
                          r.claims.find((c) => c.passages?.[pid]) ||
                            r.claims.find((c) => c.pages.includes(pid)),
                        )
                      }
                    >
                      <FileText size={17} />
                      <span>
                        {i + 1}. {r.sources[pid].title}
                        <small>{meta(r.sources[pid])}</small>
                      </span>
                      <ArrowUpRight size={15} />
                    </button>
                  ))}
                </details>
                <button
                  onClick={copy}
                  title="Copy answer and citations"
                  aria-label="Copy answer"
                >
                  {copied === true ? <Check size={16} /> : <Copy size={16} />}
                  {copied === "failed" ? "Copy unavailable" : ""}
                </button>
              </div>
            </>
          )}
        </MessageContent>
      </Message>
    </div>
  );
}

function App({ demo }) {
  const [chats, setChats] = useState(restore),
    [current, setCurrent] = useState(chats[0].id);
  const [machine, setMachine] = useState({ phase: "checking" }),
    [busy, setBusy] = useState(null),
    [filter, setFilter] = useState(""),
    [drawer, setDrawer] = useState(false),
    [collapsed, setCollapsed] = useState(false);
  const editor = useRef(),
    generation = useRef(0),
    working = useRef(false);
  const chat = chats.find((c) => c.id === current) || chats[0],
    turns = chat.turns;
  const update = (cid, fn) =>
    setChats((all) => all.map((c) => (c.id === cid ? fn(c) : c)));
  function draft(value) {
    update(chat.id, (c) => ({ ...c, draft: value }));
    editor.current?.focus();
  }
  function select(cid) {
    setCurrent(cid);
    setDrawer(false);
    setFilter("");
  }
  function newChat() {
    const c = chats.find((x) => !x.turns.length && !x.draft) || empty();
    if (!chats.includes(c)) setChats((a) => [c, ...a]);
    select(c.id);
    setTimeout(() => editor.current?.focus(), 20);
  }
  function remove(c) {
    if (c.id === busy || !confirm("Delete this chat from this tab?")) return;
    const next = chats.filter((x) => x.id !== c.id);
    if (!next.length) next.push(empty());
    setChats(next);
    if (c.id === current) select(next[0].id);
  }
  useEffect(() => {
    try {
      sessionStorage.setItem(
        storage,
        JSON.stringify({
          at: Date.now(),
          chats: [chat, ...chats.filter((c) => c !== chat)].map((c) => ({
            ...c,
            draft: "",
          })),
        }),
      );
    } catch {
      sessionStorage.removeItem(storage);
    }
  }, [chats, current]);
  async function state(action) {
    const n = ++generation.current;
    if (action) setMachine({ phase: "checking" });
    try {
      const x = await api("/agent", action ? { action } : undefined);
      if (n === generation.current) setMachine(x);
      return x;
    } catch (e) {
      if (n === generation.current)
        setMachine({ phase: "failed", error: errors[e.message] });
      throw e;
    }
  }
  useEffect(() => {
    state().catch(() => {});
    const t = setInterval(() => {
      if (!working.current && !document.hidden) state().catch(() => {});
    }, 5000);
    return () => clearInterval(t);
  }, []);
  async function send(ev) {
    ev.preventDefault();
    const q = chat.draft.trim();
    if (!q || working.current) return;
    working.current = true;
    setBusy(chat.id);
    const turn = {
      id: id(),
      q,
      r: { status: machine.phase === "ready" ? "starting" : "loading" },
    };
    const parent = [...turns]
      .reverse()
      .find((t) => t.key && t.r.status === "answered")?.key;
    setChats((a) => [
      { ...chat, draft: "", turns: [...turns, turn] },
      ...a.filter((x) => x.id !== chat.id),
    ]);
    function patch(data) {
      update(chat.id, (c) => ({
        ...c,
        turns: c.turns.map((t) => (t.id === turn.id ? { ...t, ...data } : t)),
      }));
    }
    try {
      let s = await state();
      if (s.phase !== "ready" && s.phase !== "loading")
        s = await state("start");
      for (let n = 0; s.phase === "loading" && n < 205; n++) {
        await delay(2000);
        s = await state();
      }
      if (s.phase !== "ready") throw Error("startup");
      const { id: key } = await api("/ask", { question: q, parent });
      patch({ key, r: { status: "starting" } });
      let r = { status: "starting" };
      do {
        r = await api(
          "/result/" +
            key +
            "?after=" +
            r.status +
            "-" +
            (r.activity?.length || 0),
        );
        patch({ r });
      } while (pending[r.status]);
    } catch (e) {
      patch({ r: { status: "error", reason: e.message } });
    } finally {
      working.current = false;
      setBusy(null);
      state().catch(() => {});
    }
  }
  const phase = machine.phase,
    online = phase === "ready",
    loading = phase === "loading" || phase === "checking";
  const toggle = () =>
    matchMedia("(max-width: 760px)").matches
      ? setDrawer((x) => !x)
      : setCollapsed((x) => !x);
  const starter = demo
    ? ["Are congenital heart disease protocols covered in the same document?"]
    : examples;
  return (
    <div
      className={
        "shell" + (drawer ? " drawer" : "") + (collapsed ? " collapsed" : "")
      }
      onKeyDown={(e) => {
        if (e.key === "Escape") setDrawer(false);
      }}
    >
      {drawer && (
        <button
          className="veil"
          aria-label="Close sidebar"
          onClick={() => setDrawer(false)}
        />
      )}
      <aside className="rail">
        <div className="railBrand">
          <img src="/mark.svg" alt="" width="31" height="31" />
          CardioCite
          <button onClick={toggle} aria-label="Close sidebar">
            <PanelLeft size={18} />
          </button>
        </div>
        <button className="newChat" onClick={newChat}>
          <SquarePen size={17} />
          New chat
        </button>
        <label className="filter">
          <Search size={16} />
          <input
            aria-label="Search chats"
            placeholder="Search chats"
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
          />
        </label>
        <div className="recents">Chats</div>
        <div className="threads">
          {chats
            .filter((c) =>
              (c.turns.map((t) => t.q).join(" ") || "New chat")
                .toLowerCase()
                .includes(filter.toLowerCase()),
            )
            .map((c) => (
              <div
                key={c.id}
                className={"thread" + (current === c.id ? " chosen" : "")}
              >
                <button onClick={() => select(c.id)}>
                  {c.id === busy ? (
                    <LoaderCircle className="spin" size={15} />
                  ) : (
                    <MessageCircle size={15} />
                  )}
                  <span>{c.turns[0]?.q || "New chat"}</span>
                </button>
                {busy !== c.id && (
                  <button
                    aria-label="Delete chat"
                    className="delete"
                    onClick={() => remove(c)}
                  >
                    <Trash2 size={15} />
                  </button>
                )}
              </div>
            ))}
        </div>
        <div className="railFoot">
          <BookOpen size={17} />
          <div>
            Cardiology guidelines
            <small>{demo ? "Demo excerpt" : "Research use only"}</small>
          </div>
        </div>
      </aside>
      <div className="stage">
        <div className="top">
          <button className="menu" aria-label="Open sidebar" onClick={toggle}>
            <PanelLeft size={19} />
          </button>
          <strong>{turns[0]?.q || "New chat"}</strong>
          <button
            className={"power " + phase}
            disabled={loading || !!busy}
            onClick={() => state(online ? "stop" : "start").catch(() => {})}
            title={online ? "Stop the agent" : "Start the agent"}
          >
            {loading ? <LoaderCircle size={14} className="spin" /> : <i />}
            {online
              ? "Ready"
              : phase === "loading"
                ? "Starting…"
                : phase === "checking"
                  ? "Connecting…"
                  : phase === "failed"
                    ? "Retry"
                    : "Start agent"}
            {online && <Power size={14} />}
          </button>
        </div>
        {machine.error && <div role="alert">{machine.error}</div>}
        {turns.length ? (
          <Conversation key={chat.id} className="chatStream" initial="instant">
            <ConversationContent className="streamInner">
              {turns.map((t) => (
                <Reply key={t.id} turn={t} retry={draft} />
              ))}
            </ConversationContent>
          </Conversation>
        ) : (
          <div className="welcome">
            <div>
              <img width="55" height="55" src="/mark.svg" alt="" />
              <h1>What would you like to explore?</h1>
              <p>
                {demo
                  ? "Demo · A short excerpt from Kramer et al. (2020)"
                  : "Ask about cardiology guidelines. Select any claim to see its source."}
              </p>
              <div className="suggestions">
                {starter.map((q, i) => {
                  const Icon = [BookOpen, Stethoscope, HeartPulse][i];
                  return (
                    <button key={q} onClick={() => draft(q)}>
                      <Icon size={20} />
                      {q}
                      <ArrowUpRight size={16} />
                    </button>
                  );
                })}
              </div>
            </div>
          </div>
        )}
        <div className="dock">
          <form onSubmit={send} className="compose">
            <textarea
              ref={editor}
              rows={2}
              placeholder={
                turns.length ? "Ask a follow-up…" : "Ask about the guidelines…"
              }
              aria-label="Message"
              value={chat.draft}
              maxLength={3000}
              onChange={(e) => draft(e.target.value)}
              onKeyDown={(e) => {
                if (
                  e.key === "Enter" &&
                  !e.shiftKey &&
                  !e.nativeEvent.isComposing
                ) {
                  e.preventDefault();
                  send(e);
                }
              }}
            />
            <div>
              <span>
                <BookOpen size={15} />
                {busy && busy !== current
                  ? "Another chat is running"
                  : loading && phase === "loading"
                    ? "Preparing search…"
                    : online
                      ? "Guideline search"
                      : "Search starts when you send"}
              </span>
              <button
                disabled={!!busy || !chat.draft.trim()}
                aria-label="Send message"
              >
                {busy ? (
                  <LoaderCircle size={18} className="spin" />
                ) : (
                  <ArrowUp size={21} />
                )}
              </button>
            </div>
          </form>
          <small>
            Research only · Check the sources · Do not enter patient data
          </small>
        </div>
      </div>
    </div>
  );
}

async function init() {
  const gate = byId("gate"),
    form = byId("signin"),
    issue = byId("issue"),
    desktop = !!byId("pass");
  try {
    const code = desktop ? location.hash.slice(1) : "";
    if (code) {
      history.replaceState(null, "", location.pathname);
      await api("/login", { code });
    }
    const s = await api("/health");
    if (!s.authenticated) {
      gate.hidden = false;
      return;
    }
    if (code) await api("/agent", { action: "start" });
    document.body.classList.add("inChat");
    byId("workspace").hidden = false;
    createRoot(byId("workspace")).render(<App demo={s.demo} />);
  } catch {
    gate.hidden = false;
    issue.textContent = "Cannot connect. Please try again.";
  }
}
byId("signin").onsubmit = async (e) => {
  e.preventDefault();
  const submit = e.target.querySelector("button");
  submit.disabled = true;
  try {
    const pass = byId("pass");
    await api(
      pass ? "/login" : "/session",
      pass ? { code: pass.value.trim() } : {},
    );
    await init();
  } catch (e) {
    byId("issue").textContent =
      e.message === "429"
        ? "Too many requests. Please try later."
        : "Could not open CardioCite.";
  } finally {
    submit.disabled = false;
  }
};
init();
