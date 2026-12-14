/*
 * Drive the exported page without a browser.
 *
 *   node check_site.cjs '[{"type":"query","value":"document"},{"type":"click","index":1}]' < index.html
 *
 * The page's own script runs against a minimal stand-in for the document. Every interface that
 * could reach a network, keep state or leave the page is a trap, so touching one fails the run.
 * The result is one observation of the page for the opening state and one after each step.
 * All expectations live in test_export.py.
 */
"use strict";
const fs = require("node:fs");
const vm = require("node:vm");

const page = fs.readFileSync(0, "utf8");
const steps = JSON.parse(process.argv[2] || "[]");

/** The few element features page.js uses. Children are elements or plain strings. */
class FakeElement {
  constructor(tag) {
    Object.assign(this, { tag, className: "", children: [], attributes: {}, dataset: {}, style: {} });
    Object.assign(this, { listeners: {}, value: "", blurred: 0 });
  }
  get textContent() {
    return this.children.map((child) => (typeof child === "string" ? child : child.textContent)).join("");
  }
  set textContent(text) {
    this.children = text === "" ? [] : [String(text)];
  }
  append(...nodes) {
    this.children.push(...nodes);
  }
  replaceChildren(...nodes) {
    this.children = nodes;
  }
  setAttribute(name, value) {
    this.attributes[name] = String(value);
  }
  addEventListener(type, listener) {
    (this.listeners[type] ||= []).push(listener);
  }
  blur() {
    this.blurred += 1;
  }
  dispatch(type, detail = {}) {
    for (const listener of this.listeners[type] || []) listener({ type, target: this, ...detail });
  }
  /** Every descendant element with this class or tag, in document order. */
  all(name) {
    const elements = this.children.filter((child) => typeof child !== "string");
    return elements.flatMap((child) => [
      ...(child.className === name || child.tag === name ? [child] : []),
      ...child.all(name),
    ]);
  }
}

const between = (open, close) => page.split(open)[1].split(close)[0];
const nodes = Object.fromEntries([...page.matchAll(/\bid="([^"]+)"/g)].map((id) => [id[1], new FakeElement(id[1])]));
nodes.payload.textContent = between('id="payload">', "</script>");
nodes.sheet.offsetWidth = 944; // a display width, to observe where the crop scrolls to

const sandbox = {
  document: { getElementById: (id) => nodes[id], createElement: (tag) => new FakeElement(tag) },
};
const TRAPS = [
  "fetch", "XMLHttpRequest", "WebSocket", "EventSource", "Worker", "Image", "importScripts", "navigator",
  "location", "history", "window", "localStorage", "sessionStorage", "indexedDB", "open",
];
/** Stands in for an interface the page must not use. Calling it or reading from it stops the run. */
function trap(name) {
  const stop = () => {
    throw new Error(`The page reached for ${name}`);
  };
  return new Proxy(function () {}, { apply: stop, construct: stop, get: stop, set: stop });
}
for (const name of TRAPS) sandbox[name] = trap(name);
vm.runInNewContext(between("<script>", "</script>"), sandbox, { timeout: 2000 });

const text = (id) => nodes[id].textContent;

function observe() {
  return {
    query: nodes.query.value,
    blurred: nodes.query.blurred,
    status: text("status"),
    selection: text("selection"),
    hits: nodes.hits.children.map((card) => ({
      id: card.dataset.passage,
      pressed: card.attributes["aria-pressed"] === "true",
      meta: card.all("hit-meta")[0].textContent,
      text: card.all("hit-text")[0].textContent,
      marked: card.all("mark").map((mark) => mark.textContent),
      action: card.all("hit-action")[0].textContent,
    })),
    boxes: nodes.boxes.children.map((box) => box.style),
    scrollLeft: nodes.scroller.scrollLeft ?? null,
    trace: {
      terms: text("trace-terms"),
      shared: text("trace-shared"),
      selected: text("trace-selected"),
      boxes: text("trace-boxes"),
    },
  };
}

const actions = {
  query({ value }) {
    nodes.query.value = value;
    nodes.query.dispatch("input");
  },
  click: ({ index }) => nodes.hits.children[index].dispatch("click"),
  example: ({ index }) => nodes.examples.children[index].dispatch("click"),
  key: ({ key }) => nodes.query.dispatch("keydown", { key }),
};

const states = [observe()];
for (const step of steps) {
  actions[step.type](step);
  states.push(observe());
}
const examples = nodes.examples.children.map((chip) => chip.textContent);
process.stdout.write(JSON.stringify({ examples, states }));
