/* Minimal offline DOM for initial rendering and refusal of blank submissions.
   No browser, filled answers, local storage, network or exported ratings. */
"use strict";
const vm = require("node:vm");
const fs = require("node:fs");
const assert = require("node:assert/strict");
const html = fs.readFileSync(0, "utf8");
const encoded = html.split('id="packet">')[1].split("</script>")[0];
const script = html.split("<script>")[1].split("</script>")[0];
class Element {
  constructor() {
    this.textContent = "";
    this.children = [];
    this.style = {};
  }
  append(child) { this.children.push(child); }
  replaceChildren() { this.children = []; }
  get options() { return this.children; }
  querySelectorAll() { return []; }
  focus() {}
}
const elements = Object.fromEntries(
  ["packet", "progress", "heading", "content", "message", "prev", "next", "export"].map(id => [id, new Element()])
);
elements.packet.textContent = encoded;
const doc = {getElementById: id => elements[id], createElement: () => new Element()};
const window = {scrollTo() {}, addEventListener() {}};
vm.runInNewContext(script, {document: doc, window}, {timeout: 1500});
const cases = JSON.parse(encoded).cases;
for (const [i, sample] of cases.entries()) {
  if (i) elements.next.onclick();
  assert.equal(elements.heading.children[1].textContent, sample.question);
  assert.match(elements.progress.textContent, /· 0 complete$/);
  assert.ok(elements.content.children.length);
}
elements.export.onclick();
assert.match(elements.message.textContent, /Please complete/);
