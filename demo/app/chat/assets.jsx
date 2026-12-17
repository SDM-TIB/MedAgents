import React, { useState } from "react";
import { JSONUIProvider, Renderer } from "@json-render/react";
import {
  ArrowUpRight,
  ChevronLeft,
  ChevronRight,
  BookOpen,
  Columns2,
} from "lucide-react";
import { view, meta } from "./viewer";
import "./visuals.css";

const pageUrl = (turn, pid) =>
  "/result/" + encodeURIComponent(turn.key) + "/" + encodeURIComponent(pid);
const imageError = (e) => {
  e.currentTarget.hidden = true;
};

// A closed reference shows the real sheet. OCR, including raw table markup, is
// deliberately confined to the viewer's explicit page-text mode.
export function Source({ turn, pid, index, current }) {
  const page = turn.r.sources[pid];
  if (!page) return null;
  const claim = current || turn.r.claims.find((c) => c.pages.includes(pid));
  return (
    <article className="sourceCard sheetCard">
      <button
        type="button"
        className="sourceHead"
        onClick={() => view(turn, pid, claim, true)}
        aria-label={"Open original page " + page.sheet + ", " + page.title}
        title={meta(page)}
      >
        <img
          loading="lazy"
          src={pageUrl(turn, pid)}
          alt=""
          onError={imageError}
        />
        <span>
          <small>
            {index + 1}, PDF {page.sheet}
            {page.year ? ", " + page.year : ""}
          </small>
          <b>{page.title}</b>
        </span>
        <ArrowUpRight aria-hidden="true" />
      </button>
    </article>
  );
}

// A visual is opt-in. The request selects a layout, never a clinical category,
// order of treatment, quantitative scale, or a derived recommendation.
function layout(question) {
  if (
    /\b(?:no|without|kein(?:e|en|er|es)?|ohne)\s+(?:(?:a|any|eine?)\s+)?(?:visual\w*|chart|diagram\w*|tabelle|table|grafik|bild)\b/i.test(
      question,
    )
  )
    return null;
  if (
    /\b(?:compar(?:e|ing|ison)|side[ -]by[ -]side|versus|vs|difference[s]?|vergleich\w*|unterschied\w*|gegenüber\w*|nebeneinander|tabelle\w*|tabellarisch\w*|as a table|in a table)\b/i.test(
      question,
    )
  )
    return "Compare";
  if (
    /\b(?:anschaulic(?:\s?h)?\w*|veranschaulic(?:\s?h)?\w*|visuell\w*|bildlich\w*|visual\w*|grafi[ks]\w*|diagram\w*|illustrat\w*|infogra\w*|schaubild|abbildung|show (?:me )?(?:a |the )?(?:figure|picture|chart|page|image)|zeig\w* .*(?:bild|grafik|seite)|schritt für schritt|step.by.step)\b/i.test(
      question,
    )
  )
    return "Reader";
  return null;
}

// Explicit requests for a visual rendition are distinct from an ordinary
// clinical comparison, which needs a fresh, evidence-backed answer.
export function wantsVisual(q = "") {
  return (
    layout(q) === "Reader" ||
    (layout(q) === "Compare" &&
      /\b(?:side[ -]by[ -]side|nebeneinander|tabelle\w*|tabellarisch\w*|as a table|in a table|visual\w*|grafik|anschaulic\w*)\b/i.test(
        q,
      ))
  );
}

function Original({ turn, claim, pid, german }) {
  const page = turn.r.sources[pid];
  return (
    <button
      type="button"
      className="openOriginal"
      title={page.title}
      aria-label={
        (german ? "Originalseite öffnen, " : "Open original page, ") +
        page.sheet
      }
      onClick={() => view(turn, pid, claim, true)}
    >
      PDF {page.sheet}
      <ArrowUpRight aria-hidden="true" />
    </button>
  );
}

function Sheet({ turn, claim, german, large }) {
  const pages = [...new Set(claim.pages)];
  const [selected, setSelected] = useState(0);
  const pid = pages[selected],
    page = turn.r.sources[pid];
  return (
    <div className={"aidSheet" + (large ? " aidFocus" : "")}>
      <div className="aidBar">
        <span>
          {[page.issuer, page.year].filter(Boolean).join(", ") ||
            (german ? "Leitlinie" : "Guideline")}
        </span>
        <Original {...{ turn, claim, pid, german }} />
      </div>
      <div className="aidBody">
        <button
          type="button"
          className="aidPage"
          onClick={() => view(turn, pid, claim, true)}
          aria-label={
            (german ? "Seite öffnen, " : "Open page, ") + page.title
          }
        >
          <img
            loading="lazy"
            src={pageUrl(turn, pid)}
            alt=""
            onError={imageError}
          />
        </button>
        <div>
          <p>{claim.text}</p>
          <small>{page.title}</small>
          {pages.length > 1 && (
            <div className="aidPills">
              {pages.map((id, i) => (
                <button
                  type="button"
                  key={id}
                  onClick={() => setSelected(i)}
                  aria-pressed={selected === i}
                  title={turn.r.sources[id].title}
                >
                  {german ? "Quelle" : "Source"}{" "}
                  {Object.keys(turn.r.sources).indexOf(id) + 1}
                </button>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

// Each card preserves one complete statement and its page set, with no free
// form markup, model-supplied links, or executable actions in the JSON spec.
function Guide({ turn, compare, german }) {
  const claims = turn.r.claims;
  const [first, setFirst] = useState(0);
  const count = compare ? 2 : 1;
  const end = Math.min(first + count, claims.length);
  const title = compare
    ? german
      ? "Im Vergleich"
      : "Side by side"
    : german
      ? "Mit der Leitlinie mitlesen"
      : "Follow along in the guideline";
  return (
    <section className="visualAid" aria-label={title}>
      <div className="aidToolbar">
        {compare ? <Columns2 /> : <BookOpen />}
        <strong>{title}</strong>
        {claims.length > count && (
          <div className="aidNav">
            <button
              type="button"
              disabled={!first}
              aria-label={german ? "Zurück" : "Previous"}
              onClick={() => setFirst(first - 1)}
            >
              <ChevronLeft />
            </button>
            <span aria-live="polite">
              {first + 1}
              {compare ? "–" + end : ""} / {claims.length}
            </span>
            <button
              type="button"
              disabled={end === claims.length}
              aria-label={german ? "Weiter" : "Next"}
              onClick={() => setFirst(first + 1)}
            >
              <ChevronRight />
            </button>
          </div>
        )}
      </div>
      <div className={compare ? "aidPair" : "aidSingle"}>
        {claims.slice(first, end).map((claim, i) => (
          <Sheet
            key={first + i}
            {...{ turn, claim, german }}
            large={!compare}
          />
        ))}
      </div>
    </section>
  );
}
export function Assets({ turn }) {
  const { r } = turn;
  const q = turn.invitation?.question || turn.q || "";
  const allowSuggestion =
    !/\b(?:no|without|kein\w*|ohne)\s+(?:(?:a|any|eine?)\s+)?(?:visual\w*|chart|diagram\w*|tabelle|table|grafik|bild)\b/i.test(
      q,
    );
  const suggested =
    allowSuggestion && ["Reader", "Compare"].includes(r.visual)
      ? r.visual
      : null;
  const type = layout(q) || (turn.visualOnly ? "Reader" : suggested);
  if (
    !type ||
    r.status !== "answered" ||
    !r.claims?.length ||
    !r.claims.every(
      (c) => c.pages?.length && c.pages.every((pid) => r.sources?.[pid]),
    )
  )
    return null;
  const german =
    /[äöüß]|\b(?:ich|wir|der|die|das|mit|was|bitte|vergleich\w*|unterschied\w*|anschaulic(?:\s?h)?\w*|zeig\w*|grafik|schaubild|tabelle\w*|visuell\w*|diagramm|dazu)\b/i.test(
      q,
    );
  const content = <VisualRenderer turn={turn} type={type} german={german} />;
  if (!layout(q) && !turn.visualOnly)
    return (
      <details className="visualSuggestion">
        <summary>
          <BookOpen />
          {german
            ? "Anschaulich mit Quellen ansehen"
            : "Explore a visual explanation"}
        </summary>
        {content}
      </details>
    );
  return content;
}
function VisualRenderer({ turn, type, german }) {
  const { r } = turn;
  const spec = {
    root: "visual",
    elements: {
      visual: { type: r.claims.length === 1 ? "Reader" : type, props: {} },
    },
  };
  // Keep all question text and data outside the spec and its expression engine.
  const components = React.useMemo(
    () =>
      Object.fromEntries(
        ["Reader", "Compare"].map((key) => [
          key,
          () => (
            <Guide turn={turn} german={german} compare={key === "Compare"} />
          ),
        ]),
      ),
    [turn.id, turn.key, turn.r, german],
  );
  return (
    <JSONUIProvider registry={components}>
      <Renderer spec={spec} registry={components} />
    </JSONUIProvider>
  );
}
