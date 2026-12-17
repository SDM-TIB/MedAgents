import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { Conversation, ConversationContent } from "./elements/conversation";
import { Message, MessageContent } from "./elements/message";
import { Research } from "./Research";
import {
  introduction,
  topics,
  fallback,
  resolveChoice,
  german,
} from "./conversation";
import {
  PanelsTopLeft,
  ArrowUp,
  ArrowUpRight,
  PanelLeft,
  SquarePen,
  Search,
  Trash2,
  BookOpen,
  Check,
  Copy,
  Video,
  LoaderCircle,
  HeartPulse,
  Stethoscope,
  MessageCircle,
  ChevronDown,
  X,
} from "lucide-react";
import {Citation, SourcePane} from "./SourcePane";
import { api, meta } from "./viewer";
import "./chat.css";
import { Meeting } from "./meeting";
import { Assets, Source, wantsVisual, canVisualize } from "./assets";
import "./cloud.css";
import "./meeting.css";
import "./luna.css";
import { ChatSearch } from "./ChatSearch";
import "./sidebar.css";

const byId = (id) => document.getElementById(id);
const delay = (ms) => new Promise((r) => setTimeout(r, ms));
const id = () => crypto.randomUUID();
const empty = () => ({ id: id(), turns: [], draft: "" });
const pending = {
  starting: "Starting research",
  writing: "Writing answer",
  formatting: "Rechecking the answer format",
  verifying: "Checking cited pages",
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
  service: "Luna couldn’t finish the answer. Please try again.",
};
const examples = [
  "What does a Class I recommendation mean?",
  "How is high blood pressure diagnosed?",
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
function Statement({ turn, claim, ids }) {
  const {selection, change} = React.useContext(Citation);
  const anchor = useRef(null);
  const active = selection?.anchor === anchor.current && !!anchor.current;
  const open = pid => {
    if (turn.r.status === "answered")
      change({turn,claim,pid,anchor:anchor.current});
  };
  useEffect(()=>{
    const node=anchor.current;
    return ()=>change(current=>current?.anchor===node ? null : current);
  },[change]);
  const pages = [...new Set(claim.pages)];
  const first = pages.find((p) => claim.passages?.[p]) || pages[0];
  // Keep the citation cluster attached to the last word even in narrow columns.
  const text = claim.text.trim();
  const split = text.search(/\S+$/u);
  return (
    <div
      ref={anchor} className={active ? "statement selectedQuote" : "statement"}
      onClick={(e) => {
        if (!e.target.closest("button") && !window.getSelection()?.toString())
          open(first);
      }}
    >
      <span className="prose">
        {text.slice(0, split)}
        <span className="citedTail">
          {text.slice(split)}
          {pages.map((pid) => (
            <button
              className="cite"
              key={pid}
              title={turn.r.sources[pid].title}
              aria-label={"Open source " + (ids.indexOf(pid) + 1)}
              disabled={turn.r.status !== "answered"}
              aria-pressed={active && selection.pid===pid}
              onClick={() => open(pid)}
            >
              {ids.indexOf(pid) + 1}
            </button>
          ))}
        </span>
      </span>
    </div>
  );
}

function Reply({ turn, retry, ask }) {
  const { r, q } = turn,
    [copied, setCopied] = useState(false);
  const [mode, setMode] = useState(null);
  const requested = mode ?? (turn.visualOnly || wantsVisual(q));
  const visual = requested && (canVisualize(r) || r.status === "writing");
  const ids = Object.keys(r.sources || {});
  // Replies already in history render immediately. For new replies, reveal
  // incoming text in small groups and attach each citation to its final word.
  const limit = r.claims?.reduce((n, c) => n + c.text.length, 0) || 0;
  const [shown, setShown] = useState(limit);
  useEffect(() => {
    if (
      !limit ||
      visual ||
      matchMedia("(prefers-reduced-motion: reduce)").matches
    ) {
      setShown(limit);
      return;
    }
    const timer = setInterval(() => {
      setShown((n) => {
        const next = Math.min(limit, n + Math.max(9, Math.ceil(limit / 95)));
        if (next === limit) clearInterval(timer);
        return next;
      });
    }, 32);
    return () => clearInterval(timer);
  }, [limit, visual]);
  let remaining = shown;
  const writing = r.status === "writing" || (!visual && shown < limit);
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
                i + 1 + ". " + r.sources[p].title + ", " + meta(r.sources[p]),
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
            <img
              width="32"
              height="32"
              className="portrait"
              src="/mark.svg"
              alt=""
            />
            Luna
          </div>
          {turn.invitation && (
            <div className="lunaIntro">{turn.invitation.lead}</div>
          )}
          {r.status !== "introduction" && !turn.visualOnly && (
            <Research r={r} />
          )}
          {r.status === "introduction" ? (
            <div className="lunaIntro">
              {r.text}
              {r.suggestions?.length > 0 && (
                <div className="topicPills">
                  {r.suggestions.map((text) => (
                    <button key={text} onClick={() => ask(text)}>
                      {text}
                      <ArrowUpRight />
                    </button>
                  ))}
                </div>
              )}
            </div>
          ) : pending[r.status] && r.status !== "writing" ? null : r.status !==
              "answered" && r.status !== "writing" ? (
            <div className="issueText">
              {r.status === "insufficient"
                ? r.fallback || fallback(q)
                : errors[r.reason] || errors.service}{" "}
              <button onClick={() => retry(turn.invitation?.question || q)}>
                {turn.invitation?.de ||
                /[äöüß]|\b(was|wie|der|die|das|ist|bei|ich)\b/i.test(q)
                  ? "Frage bearbeiten"
                  : "Edit question"}
              </button>
            </div>
          ) : (
            <>
              {!visual &&
                r.claims.map((c, i) => {
                  const size = remaining;
                  remaining -= c.text.length;
                  if (size <= 0) return null;
                  if (remaining < 0)
                    return (
                      <div key={i} className="statement typing">
                        {c.text.slice(0, size).replace(/\s+\S*$/u, "")}
                      </div>
                    );
                  return <Statement key={i} turn={turn} claim={c} ids={ids} />;
                })}
              {!writing && (
                <>
                  {mode !== false && <Assets turn={turn} direct={visual} />}
                  <div className="replyActions">
                    <details className="evidenceList">
                      <summary>
                        <BookOpen size={16} />
                        {ids.length} {ids.length === 1 ? "source" : "sources"}
                        <ChevronDown size={14} />
                      </summary>
                      <div className="pageList">
                        {ids.map((pid, i) => (
                          <Source key={pid} turn={turn} pid={pid} index={i} />
                        ))}
                      </div>
                    </details>
                    {canVisualize(r) && (
                      <button className="switchView" aria-pressed={!!visual}
                        onClick={() => setMode(!visual)}>
                        <PanelsTopLeft size={15}/>
                        {visual ? "Read text" : "Visualize"}
                      </button>
                    )}
                    <button
                      onClick={copy}
                      title="Copy answer and citations"
                      aria-label="Copy answer"
                    >
                      {copied === true ? (
                        <Check size={16} />
                      ) : (
                        <Copy size={16} />
                      )}
                      {copied === "failed" ? "Copy unavailable" : ""}
                    </button>
                  </div>
                </>
              )}
            </>
          )}
        </MessageContent>
      </Message>
    </div>
  );
}

function presentationOnly(q) {
  const words = q.toLowerCase().match(/[\p{L}\p{N}]+/gu) || [];
  return (
    words.length > 0 &&
    words.every((w) =>
      /^(?:a|as|an|in|the|of|that|it|this|show|make|please|can|you|me|visuali[sz]e|visually|visual|chart|diagram|table|graphic|overview|summary|gib|zeig|bitte|mach|mir|mal|das|dazu|als|ein|eine|einer|was+|gut|aus|übersicht|übersichtlich|tabelle|grafik|bild|diagramm|visualisier(?:e|en)?|visualisierung|bitte|anschaulich\w*|anschaulic|hdazu)$/.test(
        w,
      ),
    )
  );
}
function App({ demo, started }) {
  const [selection, change] = useState(null);
  const [calling, setCalling] = useState(false);
  const [chats, setChats] = useState(restore),
    [current, setCurrent] = useState(chats[0].id);
  const [machine, setMachine] = useState({ phase: "checking" }),
    [busy, setBusy] = useState(null),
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
    change(null);
    setCurrent(cid);
    setDrawer(false);
  }
  function newChat() {
    const c = chats.find((x) => !x.turns.length && !x.draft) || empty();
    if (!chats.includes(c)) setChats((a) => [c, ...a]);
    select(c.id);
    setTimeout(() => editor.current?.focus(), 20);
  }
  const [pendingDelete, setPendingDelete] = useState(null);
  const deleteDialog = useRef(null);
  function dismissDelete() {
    deleteDialog.current.close();
    setPendingDelete(null);
  }
  function remove(c) {
    dismissDelete();
    if (!c || c.id === busy) return;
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
      if (n === generation.current) {
        if (e.message === "401") {
          sessionStorage.removeItem(storage);
          location.reload();
          return;
        }
        setMachine({ phase: "failed", error: errors[e.message] });
      }
      throw e;
    }
  }
  useEffect(() => {
    state(started ? "start" : undefined).catch(() => {});
    const t = setInterval(() => {
      if (!working.current && !document.hidden) state().catch(() => {});
    }, 5000);
    const refresh = () => {
      if (!document.hidden && !working.current) state().catch(() => {});
    };
    document.addEventListener("visibilitychange", refresh);
    return () => {
      clearInterval(t);
      document.removeEventListener("visibilitychange", refresh);
    };
  }, []);
  async function send(ev, voice) {
    ev?.preventDefault();
    const q = voice || chat.draft.trim();
    if (!q || working.current) return;
    working.current = true;
    setBusy(chat.id);
    let invitation = resolveChoice(q, turns);
    const turn = {
      invitation,
      id: id(),
      q,
      r: { status: machine.phase === "ready" ? "starting" : "loading" },
    };
    // Only the active chat can supply a parent. A visual reuses an older key.
    const lastJob = turns.findLastIndex(
      (t) =>
        t.key &&
        !t.visualOnly &&
        ["answered", "introduction", "insufficient"].includes(t.r.status),
    );
    const parent = turns[lastJob]?.key;
    const localTurns = turns
      .slice(lastJob + 1)
      .filter((t) => t.visualOnly || t.r.status === "introduction")
      .map((t) => ({
        question: t.q,
        answer: t.visualOnly ? "[Previous answer shown visually]" : t.r.text,
      }));
    setChats((a) => [
      { ...chat, draft: voice ? chat.draft : "", turns: [...turns, turn] },
      ...a.filter((x) => x.id !== chat.id),
    ]);
    function patch(data) {
      update(chat.id, (c) => ({
        ...c,
        turns: c.turns.map((t) => (t.id === turn.id ? { ...t, ...data } : t)),
      }));
    }
    try {
      const previous = turns.at(-1);
      // A request solely to reformat the last answer can reuse its checked
      // citations. New topics and clinical follow-ups always go to retrieval.
      if (
        !voice &&
        previous?.r.status === "answered" &&
        wantsVisual(q) &&
        presentationOnly(q)
      ) {
        patch({ r: previous.r, key: previous.key, visualOnly: true });
        return;
      }
      const intro = !invitation && introduction(q, turns);
      if (intro) {
        const r = {
          status: "introduction",
          text: intro,
          suggestions: topics(q, turns),
        };
        patch({ r });
        return { ...turn, r };
      }
      let s = await state();
      if (s.phase !== "ready" && s.phase !== "loading")
        s = await state("start");
      for (let n = 0; s.phase === "loading" && n < 205; n++) {
        await delay(2000);
        s = await state();
      }
      if (s.phase !== "ready") throw Error("startup");
      const { id: key } = await api("/ask", {
        question: invitation?.question || q,
        chat: !voice && !invitation,
        locale: german(q, turns) ? "de" : "en",
        parent,
        localTurns,
      });
      patch({ key, r: { status: "starting" } });
      let r = { status: "starting" };
      do {
        r = await api(
          "/result/" +
            key +
            "?live=1&after=" +
            r.status +
            "-" +
            (r.activity?.length || 0) +
            (r.status === "writing" ? "-" + r.claims.length : ""),
        );
        if (r.example)
          invitation = {
            lead: r.example,
            question: r.example,
            de: german(r.example, turns),
          };
        if (r.status === "insufficient")
          r.fallback = invitation
            ? invitation.de
              ? "Für dieses Beispiel habe ich keine eindeutige Stelle gefunden. Schreib „Überrasch mich“ für ein anderes Beispiel."
              : "I couldn’t verify this example. Say “Surprise me” for another example."
            : fallback(q, turns);
        patch({ r, invitation });
      } while (pending[r.status]);
      return { ...turn, key, r };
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
  useEffect(() => {
    if (!online) setCalling(false);
  }, [online]);
  if (!online)
    return (
      <div className="launch">
        <div className="launchCard">
          <img
            className="portrait"
            width="82"
            height="82"
            alt=""
            src="/mark.svg"
          />
          <h1>
            {loading
              ? "Getting Luna ready"
              : phase === "failed"
                ? "Let’s reconnect"
                : "Start Luna"}
          </h1>
          <p role="status">
            {phase === "loading"
              ? "Connecting Luna to the cardiology guidelines. This may take a minute."
              : phase === "checking"
                ? "Checking your connection…"
                : phase === "failed"
                  ? machine.error ||
                    "Guideline search could not start. Please try again."
                  : "Luna is an AI assistant from TIB, powered by CardioCite. Ask about cardiology guidelines and explore the original pages."}
          </p>
          {loading ? (
            <div className="launchProgress">
              <span className="breathe" aria-hidden="true">
                <i />
                <i />
                <i />
              </span>
              {phase === "loading" ? "Starting search" : "Connecting"}
            </div>
          ) : (
            <button
              className="primary"
              onClick={() => state("start").catch(() => {})}
            >
              {phase === "failed" ? "Retry" : "Start Luna"}{" "}
              <ArrowUpRight size={18} />
            </button>
          )}
          {phase === "loading" && (
            <button
              className="cancelStart"
              onClick={() => state("stop").catch(() => {})}
            >
              Cancel
            </button>
          )}
        </div>
      </div>
    );
  const recent = chats.filter((c) => c.turns.length);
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
      <dialog
        ref={deleteDialog}
        className="deleteDialog"
        aria-labelledby="deleteTitle"
        aria-describedby="deleteNote"
        onCancel={() => setPendingDelete(null)}
        onKeyDown={(e) => e.stopPropagation()}
        onClick={(e) => { if (e.target === e.currentTarget) dismissDelete(); }}
      >
        <div>
          <h2 id="deleteTitle">Delete chat?</h2>
          <p id="deleteNote">This chat will be removed from this tab. You can’t undo this.</p>
          <div className="deleteActions">
            <button onClick={dismissDelete}>Cancel</button>
            <button className="removeChat" onClick={() => remove(pendingDelete)}>Delete chat</button>
          </div>
        </div>
      </dialog>
      <aside className="rail">
        <div className="railBrand">
          <span className="brandText"><img src="/mark.svg?v=3" width="30" height="30" alt="" />CardioCite</span>
          <button onClick={() => {change(null);toggle()}} aria-label="Close sidebar">
            <PanelLeft size={18} />
          </button>
        </div>
        <button className="newChat" onClick={newChat}>
          <SquarePen size={17} />
          New chat
        </button>
        <ChatSearch chats={recent} select={select} calling={calling} />
        {recent.length > 0 && <div className="recents">Recent chats</div>}
        <div className="threads">
          {recent.map((c) => (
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
                  onClick={() => {
                    setPendingDelete(c);
                    deleteDialog.current.showModal();
                  }}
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
            <small>{demo ? "Demo excerpt" : "For research use"}</small>
          </div>
        </div>
      </aside>
      <div className="stage">
        <div className="top">
          <button className="menu" aria-label="Open sidebar" onClick={() => {change(null);toggle()}}>
            <PanelLeft size={19} />
          </button>
          <div className="contact">
            <span>
              <img
                src="/mark.svg"
                className="portrait"
                alt=""
                width="42"
                height="42"
              />
            </span>
            <div>
              Luna
              <small>
                TIB’s AI assistant <span>powered by CardioCite</span>
              </small>
            </div>
          </div>
          <button
            className="phone videoBtn"
            aria-label="Video call with Luna"
            title="Video call with Luna"
            onClick={() => {change(null);setCalling("video")}}
            disabled={!!busy}
          >
            <Video /> Video call
          </button>
        </div>
        {calling && (
          <Meeting
            close={() => setCalling(false)}
            waiting={!!busy}
            latest={turns.at(-1)}
            previous={[...turns]
              .reverse()
              .find((t) => t.key && t.r.status === "answered")}
            newChat={newChat}
            ask={(line) => send(null, line)}
          />
        )}
        {machine.error && <div role="alert">{machine.error}</div>}
        {turns.length ? (
          <Citation.Provider value={{selection,change}}>
          <Conversation key={chat.id} className="chatStream" initial="instant">
            <ConversationContent className="streamInner">
              {turns.map((t) => (
                <Reply
                  key={t.id}
                  turn={t}
                  retry={draft}
                  ask={(text) => send(null, text)}
                />
              ))}
            </ConversationContent>
          </Conversation>
          </Citation.Provider>
        ) : (
          <div className="welcome">
            <div>
              <img
                src="/mark.svg"
                alt=""
                className="portrait welcomePortrait"
                width="78"
                height="78"
              />
              <h1>Hi, I’m Luna.</h1>
              <p>
                {demo
                  ? "A short demo excerpt from Kramer et al. (2020)"
                  : "I’m an AI assistant from TIB, powered by CardioCite. I can help you understand cardiology guidelines and find the pages behind each answer."}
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
                turns.length
                  ? "Ask a follow-up…"
                  : "Ask Luna about the guidelines…"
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
            Luna helps with research. Please check the sources and keep patient
            details private.
          </small>
        </div>
      </div>
      {selection && !calling && turns.includes(selection.turn) &&
        <SourcePane selection={selection} change={change}
          key={selection.turn.id + "-" + selection.turn.r.claims.indexOf(selection.claim)}/>}
    </div>
  );
}

async function init(started = false) {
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
    gate.hidden = true;
    document.body.classList.add("inChat");
    byId("workspace").hidden = false;
    createRoot(byId("workspace")).render(
      <App demo={s.demo} started={started || !!code} />,
    );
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
    await init(true);
  } catch (e) {
    byId("issue").textContent =
      e.message === "429"
        ? "Too many requests. Please try later."
        : "Could not connect to Luna.";
  } finally {
    submit.disabled = false;
  }
};
init();
