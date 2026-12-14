"use strict";
/*
 * CardioCite open example: word search over the record embedded in this page.
 *
 * The script reads the record once, then only reacts to typing and clicks. It loads nothing,
 * stores nothing and sends nothing. The ranking rule is the one of demo.search in Python,
 * and the offline tests compare both.
 */
(() => {
  const byId = (id) => document.getElementById(id);

  /** Create an element with a class and children. A child is an element or plain text. */
  function make(tag, className, ...children) {
    const node = document.createElement(tag);
    node.className = className;
    node.append(...children);
    return node;
  }

  const count = (number, singular, plural) => `${number} ${number === 1 ? singular : plural}`;

  const { record, examples, query: openingQuery } = JSON.parse(byId("payload").textContent);
  const passages = record.passages;
  const [cropWidth, cropHeight] = record.size_px;
  const NONE = "None";

  const view = {
    query: byId("query"),
    examples: byId("examples"),
    status: byId("status"),
    hits: byId("hits"),
    selection: byId("selection"),
    scroller: byId("scroller"),
    sheet: byId("sheet"),
    boxes: byId("boxes"),
    traceTerms: byId("trace-terms"),
    traceShared: byId("trace-shared"),
    traceSelected: byId("trace-selected"),
    traceBoxes: byId("trace-boxes"),
  };

  /* Search. Pure functions of the record and the query. */

  const WORD = /[a-z0-9]+/g;

  /** The distinct lowercase ASCII letter or digit runs of a text. */
  const terms = (text) => new Set(text.toLowerCase().match(WORD) || []);

  /** Passages that share a term with the query. Most shared terms first, ties in printed order. */
  function rank(query) {
    const wanted = terms(query);
    return passages
      .map((passage) => ({
        passage,
        shared: [...terms(passage.text)].filter((term) => wanted.has(term)).sort(),
      }))
      .filter((hit) => hit.shared.length > 0)
      .sort((first, second) => second.shared.length - first.shared.length);
  }

  /** Split a passage into plain text and mark elements around the shared terms. */
  function marked(text, shared) {
    const parts = [];
    let end = 0;
    // Lowercasing keeps the length of this ASCII excerpt, so the positions fit the original.
    for (const word of text.toLowerCase().matchAll(WORD)) {
      if (!shared.includes(word[0])) continue;
      const stop = word.index + word[0].length;
      parts.push(text.slice(end, word.index), make("mark", "", text.slice(word.index, stop)));
      end = stop;
    }
    parts.push(text.slice(end));
    return parts;
  }

  /* View. `hits` is the current ranking, `selected` the hit whose boxes are drawn. */

  let hits = [];
  let selected = null;

  /** One match as a button. Its label is filled in by select(). */
  function card(hit) {
    const { passage, shared } = hit;
    hit.action = make("span", "hit-action");
    hit.card = make(
      "button",
      "hit",
      make("span", "hit-meta", `${passage.id} · ${passage.kind} · ${count(shared.length, "shared term", "shared terms")}`),
      make("span", "hit-text", ...marked(passage.text, shared)),
      hit.action,
    );
    hit.card.type = "button";
    hit.card.dataset.passage = passage.id;
    hit.card.addEventListener("click", () => select(hit));
    return hit.card;
  }

  /** One recorded pixel box over the crop, in percent so that it follows any display size. */
  function overlay([left, top, right, bottom]) {
    const box = make("div", "box");
    box.style.left = `${(100 * left) / cropWidth}%`;
    box.style.top = `${(100 * top) / cropHeight}%`;
    box.style.width = `${(100 * (right - left)) / cropWidth}%`;
    box.style.height = `${(100 * (bottom - top)) / cropHeight}%`;
    return box;
  }

  const boxText = (boxes) => boxes.map((box) => `[${box.join(", ")}]`).join(" ");

  /** Steps 5 and 6 of the page: what the search and the highlight currently work with. */
  function trace() {
    const wanted = [...terms(view.query.value)].sort();
    view.traceTerms.textContent = wanted.length ? wanted.join(" · ") : NONE;
    view.traceShared.textContent = hits.length
      ? hits.map((hit) => `${hit.passage.id}: ${hit.shared.join(", ")}`).join(" · ")
      : NONE;
    view.traceSelected.textContent = selected ? `${selected.passage.id} · ${selected.passage.kind}` : NONE;
    view.traceBoxes.textContent = selected ? boxText(selected.passage.boxes_px) : NONE;
  }

  /** Highlight one hit in the crop, or clear the highlight when there is none. */
  function select(hit) {
    selected = hit;
    for (const other of hits) {
      const on = other === selected;
      other.card.setAttribute("aria-pressed", String(on));
      other.action.textContent = on ? "Highlighted in the crop" : "Show in the crop";
    }
    const boxes = selected ? selected.passage.boxes_px : [];
    view.boxes.replaceChildren(...boxes.map(overlay));
    view.selection.textContent = selected
      ? `${selected.passage.id} · ${count(boxes.length, "highlighted box", "highlighted boxes")}`
      : "Nothing highlighted";
    if (selected) {
      // On a narrow screen the crop scrolls sideways. Bring the start of the passage into view.
      // The scroller's padding leaves a little of the preceding print visible.
      view.scroller.scrollLeft = (view.sheet.offsetWidth * boxes[0][0]) / cropWidth;
    }
    trace();
  }

  function statusText() {
    if (hits.length) return `${hits.length} of ${count(passages.length, "passage", "passages")}`;
    return terms(view.query.value).size
      ? "No matching words in this excerpt"
      : "Type a word that appears in the excerpt";
  }

  /** Rank again after the query changed. A selected passage stays selected while it still matches. */
  function search() {
    const keep = selected && selected.passage.id;
    hits = rank(view.query.value);
    view.hits.replaceChildren(...hits.map(card));
    view.status.textContent = statusText();
    select(hits.find((hit) => hit.passage.id === keep) || hits[0] || null);
  }

  /* Wiring */

  for (const example of examples) {
    const chip = make("button", "chip", example);
    chip.type = "button";
    chip.addEventListener("click", () => {
      view.query.value = example;
      search();
    });
    view.examples.append(chip);
  }

  view.query.addEventListener("input", search);
  // There is no form to submit. Enter closes the on-screen keyboard instead.
  view.query.addEventListener("keydown", (event) => {
    if (event.key === "Enter") view.query.blur();
  });

  view.query.value = openingQuery;
  search();
})();
