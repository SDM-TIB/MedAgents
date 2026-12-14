"""Create the private German results edition without changing the source deck.

Run from the repository root. The source must have its registered digest. All
results are rendered as ordinary HTML, so the file also prints without scripts.
"""

from __future__ import annotations

import argparse
import os
from datetime import date
from html import escape
from pathlib import Path

from bs4 import BeautifulSoup

from eval.core import ROOT, read, require, sha

from . import figures, measurements

STYLESHEET = Path(__file__).with_name("deck.css")
SOURCE = ROOT.parent / "praesentation/praesentation.html"
PLAN_COUNT = 21

# Changes apply only to the copy and only at known positions in the registered
# source. Keep the agreed implementation, current rights and proposal distinct.
COPY_NOTES = (
    (
        "<title>CardioCite — Resource Paper</title>",
        "<title>CardioCite · Ergebnisse und Studienplan</title>",
    ),
    (
        '<strong>Codex SDK</strong> <span class="ev-sub">(nativ)</span>',
        '<strong>Codex CLI</strong> <span class="ev-sub">(High)</span>',
    ),
    (
        "Standard-Harness der Frontier-Referenz (identisch zu Inkling)",
        "Lokale CLI mit bestehender Anmeldung und hoher Denktiefe",
    ),
    ("gleiche Laufzeit- und Schrittbudgets", "gleiche Zeitgrenzen und feste Suchbudgets"),
    (">eindeutige PDFs</text>", ">Werke im Katalog</text>"),
    ("230 eindeutige PDFs</span>", "230 Werke im Katalog</span>"),
    (">SHA-256 der PDF</td>", ">SHA-256 des Werks</td>"),
    ("2.392 eigene Seitenbilder", "2.392 verschiedene Bilder"),
    ("allen 230 PDFs an.", "allen 230 Werken an."),
    ("230 PDFs in Familien,", "230 Werke in Familien,"),
    (
        "Nur was messbar besser abschneidet, bleibt. Genau eine beste Suchkonfiguration wird fixiert und bildet die identische Basis für alle Antwortstufen.",
        "Eine Kombination muss die Auswahlregel erfüllen. Für alle Stufen mit Zugriff auf Quellen wird genau eine Suche festgelegt.",
    ),
    ("dieselbe beste Suche", "dieselbe festgelegte Suche"),
    ("eine eingefrorene Fusion", "eine festgelegte Suche"),
    ("3. Faktentreue stabil", "3. Faktentreue prüfen"),
    (", menschlich kalibriert</td>", ", fachliche Prüfung offen</td>"),
    (
        'Faktentreue stabil <span class="ev-sub">(Nichtunterlegenheit)</span>, verblindeter Paarvergleich',
        'Faktentreue prüfen <span class="ev-sub">(Nichtunterlegenheit)</span>, verblindeter Paarvergleich',
    ),
    (
        "<strong>Hauptergebnis und Endmessung:</strong> Richtig und vollständig belegt im einmaligen Lauf auf dem gesperrten Test-Set.",
        "<strong>Geplanter Endpunkt</strong> · Vollständigkeit mit Bildbelegen im einmaligen Testlauf.",
    ),
    (
        "Gepaarter Vergleich mit 95-%-Konfidenzintervallen über Dokumentfamilien, Laufzeit und unabhängiger fachärztlicher Stichprobe.",
        "Gepaarte 95-%-Intervalle über Dokumentfamilien und Laufzeiten. Die fachärztliche Stichprobe steht aus.",
    ),
    ("verblindete Bildprüfung &amp; Fachärzte", "verblindete Bildprüfung, fachliche Prüfung offen"),
    (
        'Open Source <span class="ev-sub">(MIT / Apache)</span> + Hash-Manifest',
        "Software unter Apache 2.0 mit Prüfsummen",
    ),
    (
        'Open Data <span class="ev-sub">(CC-BY)</span>, persistent via DOI',
        "Einzelfreigabe und persistenter Zugang stehen aus",
    ),
    ("Freigabe je Werk mit Betreuung geklärt", "Freigabe je Werk erforderlich"),
    (
        'Open Source <span class="ev-sub">(GitHub + Zenodo-Archiv)</span>',
        "Softwareexport lokal vorbereitet",
    ),
    ('<span class="z-badge z-zen">Zenodo</span>', '<span class="z-badge z-loc">Privat</span>'),
    (
        "Unveränderlicher Ordner je Lauf (Commit, Seed, Laufzeit, Traces); öffentliche Traces ohne geschützte Texte",
        "Eigener Ordner je Lauf mit Commit, Seed, Laufzeit und geschützten Protokollen",
    ),
    (
        "Fragen, Lücken, Bildbelege (<code>page_id</code>, <code>box</code>), Prüfprotokoll, Hash-Sperre vor Test",
        "Code und Prüfsummen im Export. Fragen, Bildbelege und Prüfprotokoll bleiben privat.",
    ),
    (
        "4-Seiten-ACM-Paper (Single-Blind) mit persistentem DOI.",
        "ACM-Beitrag mit bis zu vier Seiten. Dauerhafter Zugang ist vorgesehen.",
    ),
    (
        "Das beste Modell wird eingefroren; alle Stufen, Skills und der Testlauf laufen dann mit diesem Modell und",
        "Nach der Auswahl durchlaufen das offene Modell und",
    ),
    ("als Referenz.\n        </div>", "als Referenz dieselben Stufen.\n        </div>"),
)


def once(source, old, new):
    require(source.count(old) == 1, f"Unexpected layout near {old[:45]}")
    return source.replace(old, new, 1)


def controls(text, total):
    text = once(
        text,
        f'<span class="counter" id="counter">1 / {PLAN_COUNT}</span>',
        f'<span class="counter" aria-live="polite" id="counter">1 / {total}</span>',
    )
    text = once(
        text,
        '<button id="grid"',
        '''<div class="r-switch" aria-label="Abschnitt">
      <button id="r-results">Ergebnisse</button><button id="r-plan">Studienplan</button>
    </div>
    <button id="grid"''',
    )
    text = once(
        text,
        "let index = 0;",
        """let index = 0;
  const firstResult = slides.findIndex(slide => slide.dataset.step === 'R');
  const firstPlan = slides.findIndex(slide => slide.dataset.step === '1');
  const resultButton = document.getElementById('r-results');
  const planButton = document.getElementById('r-plan');
  function openSection(first) { toggleOverview(false); show(first); }
  resultButton.addEventListener('click', () => openSection(firstResult));
  planButton.addEventListener('click', () => openSection(firstPlan));
  document.querySelectorAll('.r-launch a').forEach(link => {
    link.addEventListener('click', e => {
      e.preventDefault();
      openSection(Number(link.hash.slice(1)) - 1);
    });
  });""",
    )
    text = once(
        text,
        "const cur = stepPos[index];",
        """const cur = stepPos[index];
    [[resultButton, cur.step === 'R'],[planButton, index >= firstPlan]].forEach(([button, active]) => {
      button.classList.toggle('section-on', active);
      button.setAttribute('aria-pressed', String(active));
    });
    if (!document.body.classList.contains('overview') && window.scrollY) window.scrollTo(0,0);""",
    )
    text = once(
        text,
        "tbLabel.textContent = 'Schritt ' + cur.step;",
        "tbLabel.textContent = cur.step === 'R' ? 'Ergebnisse' : 'Schritt ' + cur.step;",
    )
    text = once(text, "'Schritt ' + cur.step + ', Folie '", "tbLabel.textContent + ', Folie '")
    text = once(
        text,
        "if (e.key === 'ArrowRight'",
        """if (e.ctrlKey || e.metaKey || e.altKey || e.defaultPrevented) return;
    if (e.key === ' ' && ['A','BUTTON'].includes(e.target.tagName)) return;
    if (e.key === 'e' || e.key === 'E') { openSection(firstResult); return; }
    if (e.key === 'p' || e.key === 'P') { openSection(firstPlan); return; }
    if (e.key === 'ArrowRight'""",
    )
    text = once(
        text,
        "history.replaceState(null, '', '#' + (index + 1));",
        "try { history.replaceState(null, '', '#' + (index + 1)); } catch (_) { /* isolated frame */ }",
    )
    text = once(
        text, "show(i);\n        toggleOverview(false);", "toggleOverview(false);\n        show(i);"
    )
    return text


def render(template, numbers, *, as_of):
    require(template.count('<section class="slide') == PLAN_COUNT, "Wrong number of plan pages")
    pages = figures.slides(numbers)
    count = len(pages)
    status = (
        "Testauswertung"
        if "test" in numbers
        else "Entwicklung"
        if "retrieval" in numbers
        else "Korpus und Fragen"
    )
    text = template
    for old, new in COPY_NOTES:
        text = once(text, old, new)
    text = once(text, "</style>", STYLESHEET.read_text(encoding="utf-8") + "\n  </style>")
    text = once(
        text,
        '<div class="kicker">Resource Paper</div>',
        '<div class="kicker">Resource Paper · Ergebnisse</div>',
    )
    launch = (
        f'<div class="r-launch"><a href="#2">Ergebnisse ansehen →</a>'
        f'<a href="#{count + 2}">Zum Studienplan</a></div>'
        f'<p class="r-source">{escape(status)} · {as_of.strftime("%d.%m.%Y")} · Forschungsstand</p>'
    )
    title, rest = text.split("</section>", 1)
    results = "\n\n".join(page.render(i, count) for i, page in enumerate(pages, 1))
    text = title + launch + "</section>\n\n" + results + "\n" + rest
    text = controls(text, PLAN_COUNT + count)
    # No private paths, model text or run identifiers in the file.
    metadata = (
        f'<meta name="cardiocite-edition" content="{numbers["edition_sha256"]}">\n'
        f'  <meta name="cardiocite-benchmark" content="{numbers["lock_sha256"]}">'
    )
    if numbers.get("provenance_sha256"):
        metadata += f'\n  <meta name="cardiocite-results" content="{numbers["provenance_sha256"]}">'
    if "concept_dev" in numbers:
        metadata += (
            f'\n  <meta name="cardiocite-umls-dev" content="{numbers["concept_dev"]["manifest_sha256"]}">'
        )
    return once(text, '<meta charset="utf-8">', '<meta charset="utf-8">\n  ' + metadata)


def check(text, source_text, images_base):
    page = BeautifulSoup(text, "html.parser")
    original = BeautifulSoup(source_text, "html.parser")
    plan = page.select(".slide:not(.result)")

    def headings(slides):
        return [s.select_one("h1, h2").get_text(" ", strip=True) for s in slides]

    require(
        len(plan) == PLAN_COUNT and headings(plan) == headings(original.select(".slide")), "Plan changed"
    )
    ids = [t["id"] for t in page.select("[id]")]
    require(len(ids) == len(set(ids)), "Duplicate identifiers")
    require(len(page.select(".slide.active")) == 1, "Invalid opening state")
    assets = [s["src"] for s in page.select("img")]
    require(len(assets) == len(original.select("img")), "Missing illustration")
    for item in assets:
        require(
            not item.startswith(("http:", "https:", "data:")) and (images_base / item).is_file(),
            "Missing local illustration",
        )
    require(not page.select("script[src], link[rel=stylesheet]"), "External resource in presentation")
    require(all(t.select("th[scope=col]") for t in page.select(".result table")), "Table has no labels")
    return {
        "slides": len(page.select(".slide")),
        "results": len(page.select(".result")),
        "tables": len(page.select(".result table")),
        "images": len(assets),
    }


def create(out, *, as_of, tables=None, spec=None, source=SOURCE):
    source = source.resolve(strict=True)
    require(
        source.is_file() and sha(source) == read(measurements.EDITION)["slides"],
        "Unrecognized presentation",
    )
    require(not out.exists() and not out.is_symlink() and out.suffix == ".html", "Use a new HTML path")
    data = measurements.load(tables, spec)
    template = source.read_text(encoding="utf-8")
    html = render(template, data, as_of=as_of)
    out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if out.parent.resolve() != source.parent:
        rel = os.path.relpath(source.parent / "img", out.parent)
        html = html.replace('src="img/', 'src="' + escape(rel) + "/")
    report = check(html, template, out.parent)
    require(sha(source) == read(measurements.EDITION)["slides"], "Source changed while rendering")
    with out.open("x", encoding="utf-8") as handle:
        handle.write(html)
    return {**report, "sha256": sha(out)}


def main():
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--as-of", type=date.fromisoformat, required=True)
    cli.add_argument("--tables", type=Path)
    cli.add_argument("--spec", type=Path)
    print(create(**vars(cli.parse_args())))


if __name__ == "__main__":
    main()
