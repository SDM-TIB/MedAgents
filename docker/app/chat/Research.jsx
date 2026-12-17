import React from "react";
import {
  BookOpen,
  Check,
  ChevronDown,
  FileImage,
  FileText,
  PenLine,
  ScanSearch,
  Search,
  ZoomIn,
} from "lucide-react";
import "./research.css";

// The activity stream contains only completed tools. The heading reflects the
// current server phase, independently from the number of completed requests.
const phases = {
  loading: "Preparing guideline search",
  starting: "Connecting to the guideline library",
  search: "Matching your question to guideline pages",
  reading: "Reviewing the evidence",
  formatting: "Rechecking the answer format",
  writing: "Writing the answer",
  verifying: "Checking the cited pages",
};
const count = (n, term) => n + " " + term + (n === 1 ? "" : "s");

function label(page) {
  return [
    page.title || "Guideline",
    page.year && !page.title?.includes(String(page.year)) && page.year,
    page.sheet != null && "PDF p. " + page.sheet,
  ]
    .filter(Boolean)
    .join(", ");
}

function detail(event) {
  if (event.tool === "skill") {
    const patient = event.name === "writing-for-patients";
    return {
      Icon: PenLine,
      name: patient
        ? "Loaded the plain-language writing guide"
        : "Loaded the clinical writing guide",
      note: patient ? "For patients and families" : "For health professionals",
      info: "This guide shapes the wording. Medical statements still require guideline sources.",
    };
  }
  if (event.tool === "search_corpus") {
    return {
      Icon: Search,
      name:
        event.initial === false
          ? "Searched for additional evidence"
          : "Searched cardiology guidelines",
      note: count(event.hits, "matching page"),
      info: event.pages?.length
        ? "Top matches in retrieval order"
        : "Search results are candidate pages. Only cited pages support the answer.",
    };
  }
  const adjacent = event.adjacent
    ? " and " + count(event.adjacent, "adjacent page")
    : "";
  return {
    Icon: event.crop ? ZoomIn : event.image ? FileImage : FileText,
    name: event.crop
      ? "Magnified a page detail"
      : event.image
        ? "Opened the original page"
        : "Retrieved page text",
    note: event.pages?.length
      ? label(event.pages[0])
      : event.image
        ? "Original scan"
        : "Digitized guideline text",
    info:
      "Retrieved the page text" +
      adjacent +
      (event.crop
        ? " with a close-up of the scan."
        : event.image
          ? " with the full page image."
          : "."),
  };
}

function Step({ event }) {
  const { Icon, name, note, info } = detail(event);
  return (
    <li>
      <details>
        <summary className="toolTop">
          <span className="stepMark">
            <Icon />
          </span>
          <span className="stepWords">
            <b>{name}</b>
            <span>{note}</span>
          </span>
          <ChevronDown />
        </summary>
        <div className="toolBody">
          {info}
          {event.pages?.length > 0 && (
            <ol>
              {event.pages.map((p, i) => (
                <li key={i}>{label(p)}</li>
              ))}
            </ol>
          )}
          <code>{event.tool === "skill" ? event.name : event.tool}</code>
        </div>
      </details>
    </li>
  );
}

export function Research({ r }) {
  const steps = (r.activity || []).filter((a) =>
    ["search_corpus", "skill", "read_page"].includes(a.tool),
  );
  const live = Boolean(phases[r.status]);
  if (!live && !steps.length) return null;
  const citations = Object.keys(r.sources || {}).length;
  const caption = [
    count(steps.length, "step"),
    citations > 0 && count(citations, "cited page"),
  ]
    .filter(Boolean)
    .join(", ");
  const title = live ? phases[r.status] : "Research";
  const heading = (
    <>
      <span className="traceSymbol" aria-hidden="true">
        {live ? <ScanSearch /> : <BookOpen />}
      </span>
      <span className="traceLabel" role={live ? "status" : undefined}>
        {title}
      </span>
      {live ? (
        <span className="traceWave" aria-hidden="true">
          <i />
          <i />
          <i />
          <i />
          <i />
        </span>
      ) : (
        <span className="traceCount">{caption}</span>
      )}
    </>
  );
  if (!steps.length)
    return (
      <div className="researchTrace inProgress">
        <div className="traceHeader">{heading}</div>
      </div>
    );
  return (
    <details
      key={live ? "live" : "done"}
      className={"researchTrace" + (live ? " inProgress" : "")}
      open={live}
    >
      <summary className="traceHeader">
        {heading}
        <ChevronDown />
      </summary>
      <ol className="traceList">
        {steps.map((event, i) => (
          <Step key={i} event={event} />
        ))}
        {!live && citations > 0 && (
          <li className="traceEnd">
            <span className="stepMark">
              <Check />
            </span>
            {count(citations, "guideline page")} cited in the answer
          </li>
        )}
      </ol>
    </details>
  );
}
