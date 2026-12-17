"use strict";
const $ = (s) => document.querySelector(s);
const button = (text, action, cls) => {
  const b = document.createElement("button");
  b.textContent = text;
  b.onclick = action;
  return b;
};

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
    .join(", ");
}
function view(item, pid, c) {
  const viewer = $("#viewer"),
    page = item.r.sources[pid],
    ids = Object.keys(item.r.sources);
  $("#tabs").replaceChildren();
  for (const key of c?.pages || [pid]) {
    const n = ids.indexOf(key) + 1,
      tab = button("Source " + n, () => view(item, key, c));
    tab.setAttribute("aria-pressed", String(key === pid));
    tab.title = item.r.sources[key].title + ", " + meta(item.r.sources[key]);
    $("#tabs").append(tab);
  }
  $("#pageTitle").textContent = page.title;
  $("#pageMeta").textContent = meta(page);
  $("#sourceHint").hidden = true;
  $("#image").className = "";
  $("#image").src = "/result/" + item.key + "/" + encodeURIComponent(pid);
  $("#zoom").textContent = "Zoom in";
  $("#paper").scrollTo(0, 0);
  if (!viewer.open) viewer.showModal();
  const chosen = $("#tabs [aria-pressed=true]");
  chosen.focus({ preventScroll: true });
  chosen.scrollIntoView({ block: "nearest", inline: "nearest" });
}
$("#image").onerror = () => {
  $("#sourceHint").hidden = false;
  $("#sourceHint").textContent = "Original page unavailable.";
};
$("#zoom").onclick = () => {
  $("#zoom").textContent = $("#image").classList.toggle("big")
    ? "Fit to page"
    : "Zoom in";
};
document
  .querySelectorAll(".x")
  .forEach((b) => (b.onclick = () => b.closest("dialog").close()));
export { api, view, meta };
