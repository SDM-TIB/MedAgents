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
    /\b(?:chart|graph|infographic|overview diagram|anschaulic(?:\s?h)?\w*|veranschaulic(?:\s?h)?\w*|visuell\w*|bildlich\w*|visual\w*|grafi[ks]\w*|diagram\w*|illustrat\w*|infogra\w*|schaubild|abbildung|show (?:me )?(?:a |the )?(?:figure|picture|chart|page|image)|zeig\w* .*(?:bild|grafik|seite)|schritt für schritt|step.by.step)\b/i.test(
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

// Display only literal labels from this statement. Never infer a score or order.
function labels(text) {
  const pattern = /\b(?:(?:Class|Klasse|Empfehlungsklasse)\s+(?:III|II[ab]?|I)|(?:Level of evidence|Evidence level|Evidenzgrad|Evidenzniveau|Level)\s+[ABC](?:-\w+)?)\b/gi;
  const tags = [...new Set(text.match(pattern) || [])];
  return tags.length <= 2 && !/\b(?:not|kein\w*|nicht|except|unless)\b/i.test(text) ? tags : [];
}

function Finding({ turn, index, german }) {
  const claim = turn.r.claims[index];
  const pages = [...new Set(claim.pages)];
  const [selected, select] = useState(0);
  const pid = pages[selected], page = turn.r.sources[pid];
  const tags = labels(claim.text);
  return (
    <article className="aidSheet">
      <div className="aidBar">
        <span className="aidIndex">{String(index+1).padStart(2,"0")}</span>
        <Original {...{ turn, claim, pid, german }} />
      </div>
      {tags.length > 0 && <div className="aidTags">{tags.map(tag => <b key={tag}>{tag}</b>)}</div>}
      <p>{claim.text}</p>
      <button className="aidPage" onClick={() => view(turn,pid,claim,true)}>
        <img src={pageUrl(turn,pid)} loading="lazy" alt="" onError={imageError} />
        <span><small>{[page.issuer,page.year].filter(Boolean).join(" ") || (german ? "Leitlinie" : "Guideline")}</small>{page.title}</span>
        <ArrowUpRight size={16} />
      </button>
      {pages.length > 1 && <div className="aidPills">{pages.map((id,i) =>
        <button key={id} aria-pressed={i===selected} onClick={() => select(i)}>
          PDF {turn.r.sources[id].sheet}
        </button>)}</div>}
    </article>
  );
}

export function canVisualize(r) {
  return r.status === "answered" && !!r.claims?.length &&
    r.claims.every(c => c.pages?.length && c.pages.every(pid => r.sources?.[pid]));
}

function Board({ turn, german, compare }) {
  const claims = turn.r.claims;
  const [first, setFirst] = useState(0);
  const count = compare ? 2 : 1;
  const starts = claims.map((_,i)=>i).filter(i=>i%count===0);
  const ids = claims.map((_,i)=>i).slice(first,first+count);
  // Only indexes enter json-render. The renderer resolves them to validated
  // statements and local page IDs, including for previously saved chats.
  const spec = {root:"board",elements:{
    board:{type:compare?"Comparison":"Spotlight",props:{},children:ids.map(i=>"item"+i)},
    ...Object.fromEntries(ids.map(i=>["item"+i,{type:"Finding",props:{index:i}}]))
  }};
  const registry = React.useMemo(()=>({
    Spotlight:({children})=><div className="aidSingle">{children}</div>,
    Comparison:({children})=><div className="aidPair">{children}</div>,
    Finding:({element:{props}})=><Finding key={props.index} index={props.index} turn={turn} german={german}/>
  }),[turn.r,turn.key,german]);
  const title = compare ? (german?"Im Vergleich":"Side by side") : (german?"Auf einen Blick":"At a glance");
  return <section className="visualAid" aria-label={title}>
    <div className="aidToolbar">
      {compare?<Columns2 size={18}/>:<BookOpen size={18}/>}<strong>{title}</strong>
      {starts.length>1 && <div className="aidNav">
        <button disabled={!first} aria-label={german?"Zurück":"Previous"} onClick={()=>setFirst(first-count)}><ChevronLeft size={16}/></button>
        <span aria-live="polite">{first/count+1} / {starts.length}</span>
        <button disabled={first+count>=claims.length} aria-label={german?"Weiter":"Next"} onClick={()=>setFirst(first+count)}><ChevronRight size={16}/></button>
      </div>}
    </div>
    {starts.length>1 && <div className="aidTrack">{starts.map(i=>
      <button key={i} aria-pressed={i===first} onClick={()=>setFirst(i)}
        aria-label={(german?"Ansicht ":"View ")+(i/count+1)} />)}</div>}
    <JSONUIProvider registry={registry}><Renderer spec={spec} registry={registry}/></JSONUIProvider>
  </section>;
}

export function Assets({ turn, direct }) {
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
  const type = layout(q) || suggested || (direct ? "Reader" : null);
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
  const content = <Board turn={turn} german={german} compare={r.claims.length > 1 && (type === "Compare" || (direct && r.visual === "Compare"))} />;
  if (!direct)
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
