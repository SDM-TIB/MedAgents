"use strict";
const $ = (s) => document.querySelector(s);
const el = (tag, text, cls) => {
  const n = document.createElement(tag);
  if (text != null) n.textContent = text;
  if (cls) n.className = cls;
  return n;
};
const icon = (name) => {
  const ns = "http://www.w3.org/2000/svg",
    s = document.createElementNS(ns, "svg"),
    u = document.createElementNS(ns, "use");
  u.setAttribute("href", "#" + name);
  s.append(u);
  s.setAttribute("aria-hidden", "true");
  return s;
};
const button = (text, action, cls) => {
  const b = el("button", text, cls);
  b.onclick = action;
  return b;
};
let selected = "";
async function api(url, data) {
  const r = await fetch(
    url,
    data
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(data),
        }
      : {},
  );
  if (!r.ok) throw Error(String(r.status));
  return r.json();
}
function meta(p) {
  return [
    p.issuer,
    p.year,
    p.printed ? "p. " + p.printed : null,
    "PDF page " + p.sheet,
  ]
    .filter(Boolean)
    .join(" · ");
}
// Only the quoted substring returned by the server can become a highlight.
// Keep the surrounding page intact so qualifiers remain visible.
let version = 0,
  activePassage = null;
function jump() {
  const hit = $("#transcript mark");
  if (hit) hit.scrollIntoView({ block: "center", inline: "nearest" });
}
function mode(text) {
  $("#image").hidden = text;
  $("#transcript").hidden = !text;
  $("#zoom").hidden = text;
  $("#scan").setAttribute("aria-pressed", String(!text));
  $("#ocr").setAttribute("aria-pressed", String(text));
  $("#jump").hidden = !text || !$("#transcript mark");
  $("#paper").scrollTo(0, 0);
  $("#sourceHint").textContent = !activePassage
    ? "No unique match found. Check the original page."
    : text
      ? "The highlight is from OCR text. Check figures and tables on the original page."
      : "Original guideline page. Switch to page text to see the highlight.";
  if (text) requestAnimationFrame(jump);
}
async function transcript() {
  const token = version,
    area = $("#transcript");
  if (area.dataset.ready === "yes") {
    mode(true);
    return;
  }
  area.textContent = "Loading page text…";
  mode(true);
  try {
    const { text } = await api(selected + "?mode=text");
    if (token !== version) return;
    const quote = activePassage?.quote,
      at = quote ? text.indexOf(quote) : -1;
    if (at >= 0) {
      area.replaceChildren(
        text.slice(0, at),
        el("mark", quote),
        text.slice(at + quote.length),
      );
    } else {
      activePassage = null;
      $("#context").hidden = true;
      area.textContent = text;
    }
    area.dataset.ready = "yes";
    if (!area.hidden) mode(true);
  } catch {
    if (token !== version) return;
    area.textContent = "Page text unavailable.";
    $("#sourceHint").textContent = "Open the original page or try again.";
  }
}
function view(item, pid, c) {
  const viewer = $("#viewer"),
    page = item.r.sources[pid],
    ids = Object.keys(item.r.sources);
  version++;
  selected = "/result/" + item.key + "/" + encodeURIComponent(pid);
  activePassage = c?.passages?.[pid] || null;
  $("#tabs").replaceChildren();
  for (const key of c?.pages || [pid]) {
    const n = ids.indexOf(key) + 1,
      tab = button("Source " + n, () => view(item, key, c));
    tab.setAttribute("aria-pressed", String(key === pid));
    tab.title = item.r.sources[key].title + " · " + meta(item.r.sources[key]);
    $("#tabs").append(tab);
  }
  $("#claimPanel").hidden = !c;
  $("#claimText").textContent = c?.text || "";
  $("#why").textContent = activePassage?.why || "";
  $("#context").hidden = !activePassage?.why;
  $("#pageTitle").textContent = page.title;
  $("#pageMeta").textContent = meta(page);
  $("#section").textContent = Array.isArray(page.section)
    ? page.section.filter(Boolean).join(" › ")
    : "";
  $("#found").hidden = typeof page.initial !== "boolean";
  $("#found").textContent = page.initial
    ? "Found in the initial search"
    : "Opened during follow-up research";
  $("#image").className = "";
  $("#image").src = selected;
  $("#zoom").textContent = "Zoom in";
  $("#transcript").dataset.ready = "no";
  $("#transcript").replaceChildren();
  if (!viewer.open) viewer.showModal();
  const chosen = $("#tabs [aria-pressed=true]");
  chosen.focus({ preventScroll: true });
  chosen.scrollIntoView({ block: "nearest", inline: "nearest" });
  $("#reading").scrollTop = 0;
  if (activePassage) transcript();
  else mode(false);
}
$("#viewer").onclose = () => {
  version++;
  selected = "";
  activePassage = null;
};
$("#image").onerror = () => {
  if (!$("#image").hidden)
    $("#sourceHint").textContent = "Original page unavailable.";
};
$("#zoom").onclick = () => {
  $("#zoom").textContent = $("#image").classList.toggle("big")
    ? "Fit to page"
    : "Zoom in";
};
$("#scan").onclick = () => mode(false);
$("#ocr").onclick = transcript;
$("#jump").onclick = jump;

document
  .querySelectorAll(".x")
  .forEach((b) => (b.onclick = () => b.closest("dialog").close()));
export { api, view, meta };
