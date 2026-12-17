import { JSDOM } from "jsdom";
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
const web = (f) => readFileSync("../web/" + f, "utf8");
const dom = new JSDOM(web("index.html"), {
  url: "https://demo.test/",
  runScripts: "outside-only",
  pretendToBeVisual: true,
});
const w = dom.window;
const $ = (s) => w.document.querySelector(s);
const pause = (ms) => new Promise((r) => setTimeout(r, ms));
w.ResizeObserver = class {
  observe() {}
  disconnect() {}
  unobserve() {}
};
w.matchMedia = () => ({ matches: false });
w.HTMLElement.prototype.scrollIntoView = () => {};
w.HTMLElement.prototype.scrollTo = () => {};
w.HTMLDialogElement.prototype.showModal = function () {
  this.open = true;
};
w.HTMLDialogElement.prototype.close = function () {
  this.open = false;
};
w.confirm = () => true;
const questions = [];
let auth = false;
const activity = [
  { tool: "search_corpus", hits: 8 },
  { tool: "skill", name: "writing-for-experts" },
  { tool: "read_page", image: true },
];
w.fetch = async (url, options) => {
  const data = options.body ? JSON.parse(options.body) : {};
  let result;
  if (url === "/health") result = { authenticated: auth };
  else if (["/login", "/session"].includes(url)) {
    auth = true;
    result = { ok: true };
  } else if (url === "/agent") result = { phase: "ready" };
  else if (url === "/ask") {
    questions.push(data);
    result = { id: String(questions.length) };
  } else if (url.endsWith("mode=text"))
    result = { text: "One exact quote here" };
  else if (url.startsWith("/result/")) {
    result = url.includes("starting-")
      ? { status: "reading", activity }
      : {
          status: "answered",
          activity,
          claims: [
            {
              text: "Answer",
              pages: ["p1"],
              passages: { p1: { quote: "exact quote", why: "Reason" } },
            },
          ],
          sources: { p1: { title: "Test source", sheet: 1 } },
        };
    if (result.status === "answered") await pause(180);
  } else throw Error(url);
  return { ok: true, json: async () => result };
};
w.eval(web("app.js"));
await pause(80);
if ($("#pass")) $("#pass").value = "example";
$("#signin button").click();
await pause(100);
assert($(".rail"));
$(".suggestions button").click();
await pause(30);
$(".compose button").click();
await pause(90);
assert.equal(w.document.querySelectorAll(".toolTop").length, 3);
$(".toolTop").click();
await pause(40);
assert($(".toolBody").textContent.includes("search_corpus"));
await pause(190);
$(".cite").click();
await pause(30);
assert.equal($("#transcript mark").textContent, "exact quote");
$("#viewer .x").click();
function type(text) {
  const input = $(".compose textarea");
  Object.getOwnPropertyDescriptor(
    w.HTMLTextAreaElement.prototype,
    "value",
  ).set.call(input, text);
  input.dispatchEvent(new w.Event("input", { bubbles: true }));
}
type("What about children?");
await pause(40);
$(".compose button").click();
await pause(270);
assert.equal(questions[1].parent, "1");
assert.equal(w.document.querySelectorAll(".pair").length, 2);
$(".newChat").click();
await pause(60);
assert($(".welcome"));
assert.equal(w.document.querySelectorAll(".thread").length, 2);
$(".thread:not(.chosen) button").click();
await pause(40);
assert.equal(w.document.querySelectorAll(".pair").length, 2);
$(".chosen .delete").click();
await pause(40);
assert.equal(w.document.querySelectorAll(".thread").length, 1);
w.close();
console.log(
  "Chat, live tools, citation highlights, follow-ups, sidebar and deletion passed",
);
