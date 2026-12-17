import { createPortal } from "react-dom";
import React, { useEffect, useRef, useState } from "react";
import { MessageCircle, Search, X, CornerDownLeft } from "lucide-react";
import { fallback } from "./conversation";

function match(chat, query) {
  const title = chat.turns[0].q;
  if (!query) return { title };
  for (const { q, r, invitation } of chat.turns) {
    const answer =
      r.status === "insufficient"
        ? r.fallback || fallback(q)
        : r.text || r.claims?.map((c) => c.text).join(" ");
    for (const text of [q, invitation?.lead, answer]) {
      if (!text) continue;
      const at = text.toLowerCase().indexOf(query);
      if (at < 0) continue;
      const end = at + query.length;
      return {
        title,
        snippet: (
          <>
            {at > 32 ? "…" : ""}
            {text.slice(Math.max(0, at - 32), at)}
            <mark>{text.slice(at, end)}</mark>
            {text.slice(end, end + 85)}
            {end + 85 < text.length ? "…" : ""}
          </>
        ),
      };
    }
  }
}

export function ChatSearch({ chats, select, calling }) {
  const dialog = useRef(null),
    input = useRef(null);
  const [query, setQuery] = useState(""),
    [active, setActive] = useState(0);
  const key = query.trim().toLowerCase();
  const results = chats
    .map((c) => ({ id: c.id, hit: match(c, key) }))
    .filter((c) => c.hit);
  function open() {
    setQuery("");
    setActive(0);
    dialog.current.showModal();
    input.current.focus();
  }
  useEffect(() => {
    function shortcut(e) {
      if (
        calling ||
        !(e.ctrlKey || e.metaKey) ||
        e.key.toLowerCase() !== "k" ||
        document.querySelector("dialog[open]")
      )
        return;
      e.preventDefault();
      open();
    }
    window.addEventListener("keydown", shortcut);
    return () => window.removeEventListener("keydown", shortcut);
  }, [calling]);
  function choose(id) {
    dialog.current.close();
    select(id);
  }
  return (
    <>
      <button
        className="searchChats"
        onClick={open}
        aria-label="Search chats"
        aria-keyshortcuts="Meta+k Control+k"
      >
        <Search /> Search chats{" "}
        <kbd aria-hidden="true">
          {/Mac/.test(navigator.platform) ? "⌘ K" : "Ctrl K"}
        </kbd>
      </button>
      {createPortal(
        <dialog
          ref={dialog}
          className="chatFinder"
          aria-label="Search chats"
          onKeyDown={(e) => e.stopPropagation()}
          onClick={(e) => {
            if (e.target === dialog.current) dialog.current.close();
          }}
        >
          <div className="findBar">
            <Search />
            <input
              ref={input}
              placeholder="Search chats"
              aria-label="Search questions and answers"
              autoComplete="off"
              value={query}
              onChange={(e) => {
                setQuery(e.target.value);
                setActive(0);
                dialog.current.querySelector(".matches").scrollTop = 0;
              }}
              onKeyDown={(e) => {
                if (!results.length || e.nativeEvent.isComposing) return;
                if (e.key === "Enter") return choose(results[active].id);
                if (!["ArrowDown", "ArrowUp"].includes(e.key)) return;
                e.preventDefault();
                const next =
                  (active + (e.key === "ArrowDown" ? 1 : -1) + results.length) %
                  results.length;
                setActive(next);
                dialog.current
                  .querySelectorAll(".match")
                  [next].scrollIntoView({ block: "nearest" });
              }}
            />
            <button
              aria-label="Close search"
              onClick={() => dialog.current.close()}
            >
              <X />
            </button>
          </div>
          <div className="matches">
            <div role="status">
              {!chats.length
                ? "Your conversations will appear here."
                : !key
                  ? "Recent chats"
                  : !results.length
                    ? "No chats found. Try another word."
                    : results.length +
                      (results.length === 1 ? " chat" : " chats")}
            </div>
            {results.map(({ id, hit }, i) => (
              <button
                key={id}
                className={"match" + (i === active ? " highlighted" : "")}
                onMouseMove={() => setActive(i)}
                onClick={() => choose(id)}
              >
                <MessageCircle />
                <span>
                  <strong>{hit.title}</strong>
                  {hit.snippet && <small>{hit.snippet}</small>}
                </span>
                {i === active && <CornerDownLeft />}
              </button>
            ))}
          </div>
        </dialog>,
        document.body,
      )}
    </>
  );
}
