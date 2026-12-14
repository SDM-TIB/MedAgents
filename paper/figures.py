"""Small, accessible result figures for a copy of the German study deck.

Each figure has a printed value. Color is supplementary. All inputs are
aggregates supplied by paper.measurements, never free text from a model.
"""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
from math import isfinite

from eval.core import require
from retrieval.metrics import SINGLES

MODELS = {
    "qwen4": "Qwen4-35B-A3B",
    "inkling2": "Inkling 2 Mini",
    "lfm3": "LFM3-VL-2B",
    "astra": "GPT-6.3 Astra",
}
UNITS = {
    "page": "Seitentext",
    "chunk": "Abschnitte",
    "context": "Mit Kontext",
    "caption": "Bildunterschrift",
    "image": "Seitenbild",
    "crop": "Grafikausschnitt",
}
ENGINES = {"bm25": "BM25", "bm25_en": "BM25 engl.", "dense": "Nemotron", "late": "PPLX"}
ORIGINS = {
    "brink": "BRINK",
    "kg_multihop": "Verknüpfte Aussagen",
    "kg_figure": "Abbildungen",
    "gap": "Gezielte Lücken",
}
DASH = "–"


def integer(value):
    return f"{int(value):,}".replace(",", ".")


def number(value, digits=1, *, signed=False):
    n = float(value)
    require(isfinite(n), "Nonfinite measurement")
    sign = "+" if signed and n > 0 else ""
    return sign + f"{n:.{digits}f}".replace(".", ",").replace("-", "−")


def pct(value, digits=1):
    if value is None or value == "":
        return DASH
    require(0 <= float(value) <= 1, "Proportion outside its range")
    return number(100 * float(value), digits) + "\u202f%"


def delta(value, digits=1):
    return DASH if value is None or value == "" else number(float(value) * 100, digits, signed=True)


def interval(bounds, *, signed=True, digits=1):
    if not bounds or any(v is None or v == "" for v in bounds):
        return DASH
    lo, hi = (number(float(v) * 100, digits, signed=signed) for v in bounds)
    return f"{lo} bis {hi}"


def method(name):
    if name not in SINGLES:
        return name.replace("rrf_", "RRF · ").replace("_", " ")
    engine, unit = name.rsplit("_", 1)
    return ENGINES[engine] + " · " + UNITS[unit]


@dataclass(frozen=True)
class Slide:
    tag: str
    title: str
    body: str
    note: str
    source: str

    def render(self, pos: int, total: int) -> str:
        caption = f"{self.tag} · {pos} von {total}"
        return (
            f'<section class="slide result" data-step="R" data-result="{pos}" '
            f'aria-label="{escape(caption)}">'
            f'<header><p class="r-label">{escape(self.tag)}</p>'
            f"<h2>{escape(self.title)}</h2></header>"
            f'<div class="r-body">{self.body}</div>'
            f"<footer><span>{escape(self.note)}</span><b>{escape(self.source)}</b></footer></section>"
        )


def table(head, rows, highlight=(), *, compact=False):
    """Accessible numeric tables. Row labels and every numeric cell are escaped."""
    head = tuple(head)
    parts = ['<div class="r-table-wrap"><table class="r-table' + (" compact" if compact else "") + '">']
    parts.append(
        "<thead><tr>" + "".join(f'<th scope="col">{escape(h)}</th>' for h in head) + "</tr></thead><tbody>"
    )
    for index, row in enumerate(rows):
        require(len(row) == len(head), "Malformed figure table")
        parts.append('<tr class="r-key">' if index in highlight else "<tr>")
        parts.append(f'<th scope="row">{escape(str(row[0]))}</th>')
        parts.extend(
            f'<td data-label="{escape(h)}">{escape(str(v))}</td>'
            for h, v in zip(head[1:], row[1:], strict=True)
        )
        parts.append("</tr>")
    return "".join(parts) + "</tbody></table></div>"


def stats(entries):
    return (
        '<dl class="r-stats">'
        + "".join(
            f"<div><dt>{escape(label)}</dt><dd>{escape(str(value))}</dd></div>" for label, value in entries
        )
        + "</dl>"
    )


def insight(title, text):
    return f'<p class="r-insight"><strong>{escape(title)}</strong> {escape(text)}</p>'


def stack(entries):
    """Horizontal part-to-whole graphic with visible segment names and exact counts."""
    total = sum(v for _, v in entries)
    require(total > 0 and all(v >= 0 for _, v in entries), "Empty or invalid distribution")
    segments = "".join(
        f'<i style="--width:{100 * n / total:.6f}%;--color:var(--r{idx})"></i>'
        for idx, (_, n) in enumerate(entries)
    )
    legend = "".join(
        f'<span><i style="--color:var(--r{idx})"></i>{escape(name)} <b>{integer(n)}</b></span>'
        for idx, (name, n) in enumerate(entries)
    )
    return f'<div><div class="r-stack" aria-hidden="true">{segments}</div><div class="r-legend">{legend}</div></div>'


def bars(rows):
    parts = ['<div class="r-bars">']
    for label, fraction, selected in rows:
        printed = pct(fraction)
        parts.append(
            f'<div class="r-bar{" r-chosen" if selected else ""}"><span>{escape(label)}</span>'
            f'<i aria-hidden="true"><em style="width:{float(fraction) * 100:.5f}%"></em></i>'
            f"<b>{printed}</b></div>"
        )
    return "".join(parts) + "</div>"


def main_findings(v):
    """Distinguish development recall, locked page agreement and judge validity."""
    search = v["retrieval"]
    (row,) = (r for r in search["rows"] if r["method"] == search["selected"] and r["stratum"] == "all")
    citations = v["diagnostics"]["test"]["citations"]
    n = citations["contrasts"]["frontier_s3"]["n"]
    name = MODELS[v["selection"]["selected"]].split("-")[0]
    arms = citations["arms"]
    body = stats(
        [
            ("Entwicklung · Recall@10", pct(row["recall_10"], 2)),
            (f"Test · {name} exakt", f"{arms['open_s3']['exact']} / {n}"),
            ("Test · Astra exakt", f"{arms['astra_s3']['exact']} / {n}"),
        ]
    )
    body += insight(
        "Seitenabgleich.",
        "Exakt zählt Agentenantworten, deren Zitate genau die hinterlegten Seiten nennen. Jede Aussage muss eine Quelle haben. Ob diese Quelle die Aussage trägt, bleibt offen.",
    )
    yield Slide(
        "Ergebnisse · Überblick",
        "Gefundene und zitierte Seiten",
        body,
        f"Recall@10 misst den mittleren Anteil gefundener Referenzbilder für {row['n']} lösbare Entwicklungsfragen. "
        "Der automatische Inhaltsprüfer scheiterte an Kontrollfällen. Eine Rangfolge nach Antwortqualität lässt sich daraus nicht ableiten.",
        "Suche und Test",
    )


def preparation(v):
    c, split = v["catalogue"], v["split"]
    full = split["overall"]
    dev, test = split["dev"], split["test"]
    q, cap = v["quality"], v["captions"]
    verdicts, origin = q["verdicts"], cap["origins"]
    body = stats(
        [
            ("Quell-PDFs", integer(c["pdfs"])),
            ("Werke im Katalog", integer(c["documents"])),
            ("Dokumentfamilien", integer(c["families"])),
        ]
    )
    body += table(
        ["Einheit", "Anzahl", "Wofür sie zählt"],
        [
            ("PDF-Seiten vor Aufteilung", integer(c["source_pages"]), "Fundstelle im Original"),
            ("Seiten im Katalog", integer(c["placements"]), "Position innerhalb des Werks"),
            ("Verschiedene Seitenbilder", integer(c["unique_images"]), "Treffer der Suche"),
            ("Verschiedene Bildfolgen", integer(c["render_sequences"]), "Abgleich gerenderter Werke"),
        ],
    )
    yield Slide(
        "Ressource · Korpus",
        "Welche Seiten wirklich verschieden sind",
        body,
        "Ein Werk liegt einzeln und in einem Sammelband vor. Beide Fassungen gehören zur selben Familie und liefern keinen Referenzbeleg.",
        "Katalog · P1",
    )

    groups = [(label, full["pairs_by_origin"][key]) for key, label in ORIGINS.items()]
    rows = [
        (label, *(part["pairs_by_origin"][key] for part in (dev, test, full)))
        for key, label in ORIGINS.items()
    ]
    rows += [
        (label, *(s[k] for s in (dev, test, full)))
        for label, k in [
            ("Fragepaare", "pairs"),
            ("Formulierungen", "formulations"),
            ("Familien", "families"),
        ]
    ]
    body = stack(groups) + table(["Herkunft", "Entwicklung", "Test", "Gesamt"], rows, (4,), compact=True)
    split_note = (
        "Pro Fall gibt es eine ärztliche und eine allgemeinverständliche Frage. "
        "Die beiden Fassungen bleiben zusammen. Keine Familie wechselt zwischen Entwicklung und Test."
    )
    if "test" in v:
        split_note = (
            "Fach- und Laienfassung bleiben je Familie zusammen. Eine lokale Prüfung las beide Fragensätze "
            "vor Festlegung des Testplans. Nur Entwicklungsdaten bestimmten die Auswahl."
        )
    yield Slide(
        "Ressource · Fragenauswahl",
        f"{full['pairs']} Fragen, je zweimal formuliert",
        body,
        split_note,
        "Aufteilung · P1",
    )

    body = stats(
        [
            ("Abbildungen im Katalog", cap["counts"]["placements"]),
            ("Verschiedene Ausschnitte", v["lettering"]["counts"]["crops"]),
            ("Teilweise erfasst", cap["status"]["partial"]),
        ]
    )
    body += stack(
        [
            ("Übernommen", origin["printed"]),
            ("Aus Druck gelesen", origin["recovered"]),
            ("Neu beschrieben", origin["generated"]),
        ]
    )
    body += insight(
        "Was im Bild fehlt, bleibt offen.",
        "Neu erzeugte Beschreibungen helfen bei der Suche. Für die Belegprüfung zählt das Bild der Originalseite.",
    )
    yield Slide(
        "Aufbereitung · Abbildungen",
        "Woher die Bildunterschriften stammen",
        body,
        f"Die separate Texterkennung im Ausschnitt lieferte {v['lettering']['counts']['search_entries']} verschiedene durchsuchbare Einträge. Unsichere Regionen blieben außen vor.",
        "Abbildungen · P1",
    )

    body = stack(
        [
            ("Ohne Befund", verdicts["clean"]),
            ("Kleinere Fehler", verdicts["minor"]),
            ("Erheblicher Fehler", verdicts["material"]),
            ("Unklar", verdicts["unclear"]),
        ]
    )
    body += table(
        ["Beobachtung", "Auswirkung auf die Recherche"],
        [
            ("Fehlender Bildblock", "Eine Fortsetzung ist im Text schwer auffindbar."),
            ("Seitenübergreifende Legende", "Die Bildunterschrift steht auf einer früheren Seite."),
            ("Umbruch und Hochstellung", "Zeilenfolge oder Zeichen können sich verändern."),
        ],
    )
    yield Slide(
        "Qualitätsprüfung · Automatisierte Sichtung",
        f"{q['checks']} Prüfungen auf {q['pages']} Seiten",
        body,
        f"Gezielte Auswahl aus {q['documents']} Werken, geprüft in vier Sitzungen derselben Modellfamilie. Die Anteile beschreiben nur diese Stichprobe. Eine ärztliche Prüfung steht aus.",
        "Sichtung · P1",
    )

    pilot = v["pilot"]
    rows = []
    for key, label in (("text", "Text"), ("numbers", "Zahlen")):
        m = pilot["overall"][key]
        rows.append(
            (
                label,
                m["n"],
                pct(m["terra"], 2),
                pct(m["astra"], 2),
                delta(m["difference"], 3),
                interval(m["interval"], digits=3),
            )
        )
    body = table(["F1", "Seiten", "Terra", "Astra", "Δ in PP", "95-%-Intervall"], rows)
    body += insight(
        "Vergleich mit der Textebene der PDFs.",
        "Die Auswertung berücksichtigt nur Seiten mit ausreichender maschinenlesbarer Referenz. Eine korrekte räumliche Zuordnung von Tabellenzellen lässt sich daraus allein nicht ableiten.",
    )
    yield Slide(
        "Vorversuch · Getrennt von der Hauptstudie",
        f"Zwei OCR-Entwürfe auf {pilot['astra']['valid']} Seiten",
        body,
        "Terra medium war bereits vorhanden. Astra low erhielt zusätzlich ein Formatbeispiel. Die Differenz in Prozentpunkten (PP) enthält beide Änderungen.",
        "OCR-Pilot · P1",
    )

    ix, units = v["index"], v["index"]["units"]
    fallbacks = ix["fallback_by_arm"]
    tr = ix["corpus_translation"]
    body = stats(
        [
            ("Seiten mit Text", integer(units["page"])),
            ("Textabschnitte", integer(units["chunk"])),
            ("Abschnitte mit Kontext", integer(units["context"])),
        ]
    )
    rows = []
    for key in ("page", "chunk", "caption"):
        item = tr[key]
        rows.append(
            (
                UNITS[key],
                integer(item["de"]),
                integer(item["changed"]),
                integer(fallbacks["bm25_en_" + key]["fallback_units"]),
            )
        )
    body += table(["Englische Suchfassung", "Deutsch", "Verändert", "Mit Rückgriff¹"], rows)
    yield Slide(
        "Index · Aufbereitung für die Suche",
        "Was die Suche tatsächlich liest",
        body,
        f"¹ Mindestens ein Fragment blieb im Original. Veränderte Einheiten können zugleich Rückgriffe enthalten. Bei {fallbacks['bm25_context']['fallback_units']} Kontexten griff die Suche auf die Standardfassung zurück.",
        "Eingaben · P2",
    )


def short_method(name):
    if name in SINGLES:
        return method(name)
    channels = name.split("+")
    require(channels[0] == "rrf" and all(c in SINGLES for c in channels[1:]), "Unknown search")
    return "RRF · " + " + ".join(ENGINES[c.rsplit("_", 1)[0]] for c in channels[1:])


def retrieval(v):
    search = v["retrieval"]
    rows = {(r["method"], r["stratum"]): r for r in search["rows"]}
    available = {m for m, k in rows if k == "all"}
    require(set(SINGLES) <= available, "Missing isolated search channel")
    selected = search["selected"]
    winner = rows[selected, "all"]
    reference = winner["reference"]
    fusions = sorted(available - set(SINGLES))

    def score(name, slice_name="all"):
        return rows.get((name, slice_name), {}).get("recall_10")

    matrix = [
        [unit, *(pct(score(engine + "_" + suffix)) for engine in ENGINES)] for suffix, unit in UNITS.items()
    ]
    body = table(["Einheit", *ENGINES.values()], matrix, compact=True)
    yield Slide(
        "Entwicklung · Nur die Suche",
        f"{len(SINGLES)} Suchkanäle im Einzelvergleich",
        body,
        f"Recall@10 über {winner['n']} beantwortbare Formulierungen. Pro Frage zählt der Anteil der gesuchten Seitenbilder unter den ersten zehn Treffern. Der Strich kennzeichnet nicht vorgesehene Kombinationen.",
        "Suchkanäle · P2",
    )
    chosen = [reference, *fusions]
    ids = {m: f"Kombination {j}" for j, m in enumerate(fusions, 1)}
    ids[reference] = method(reference)
    data = []
    for m in chosen:
        r = rows[m, "all"]
        data.append(
            [
                ids[m],
                pct(r["recall_10"]),
                pct(r["complete_10"]),
                delta(r["delta_10"]) if m != reference else DASH,
                interval([r["ci_low"], r["ci_high"]]) if m != reference else DASH,
            ]
        )
    body = table(
        ["Verfahren", "Recall@10", "Alle Seiten", "Δ in PP", "95-%-Intervall"],
        data,
        (chosen.index(selected),),
        compact=True,
    )
    descriptions = "".join(
        f"<li><b>{ids[m]}</b> {escape('  /  '.join(method(c) for c in m.split('+')[1:]))}</li>"
        for m in fusions
    )
    body += '<ul class="r-list">' + descriptions + "</ul>"
    yield Slide(
        "Entwicklung · Auswahl nach festgelegter Regel",
        "Wann eine Kombination gewinnt",
        body,
        "Blau markiert die festgelegte Suche. Die Tabelle zeigt gepaarte 95-%-Intervalle. Für die Auswahl musste auch die für drei Vergleiche korrigierte Untergrenze über null liegen.",
        "Auswahl · P2",
    )

    body = stats(
        [
            ("Recall@1", pct(winner["recall_1"])),
            ("Recall@3", pct(winner["recall_3"])),
            ("Recall@10", pct(winner["recall_10"])),
        ]
    )
    by_target = []
    for tag, label in (("text", "Text und Tabellen"), ("figure", "Abbildungen"), ("all", "Alle Belege")):
        m = rows[selected, tag]
        by_target.append([label, m["n"], m["families"], pct(m["recall_10"]), pct(m["complete_10"])])
    body += table(["Belegart", "Fragen", "Familien", "Recall@10", "Alle Seiten"], by_target, (2,))
    yield Slide(
        "Entwicklung · Festgelegte Suche",
        ids[selected],
        body,
        "Bei „Alle Seiten“ mussten sämtliche erforderlichen Bilder unter den ersten zehn Treffern sein. Eine Frage kann mehrere Belegarten enthalten. Lückenfragen zählen hier nicht mit.",
        "Treffer · P2",
    )
    if "supplement" in v:
        add = {(r["method"], r["stratum"]): r for r in v["supplement"]}
        labels = {
            "editor": "Seitentext im Bildblock",
            "lettering": "Beschriftung im Ausschnitt",
            "frozen+editor": "Suche + Bildblock",
            "frozen+lettering": "Suche + Beschriftung",
        }
        data = [["Festgelegte Suche", pct(score(selected)), pct(score(selected, "figure")), DASH, DASH]]
        for k, name in labels.items():
            r = add[k, "all"]
            data.append(
                [
                    name,
                    pct(r["recall_10"]),
                    pct(add[k, "figure"]["recall_10"]),
                    delta(r["delta_10"]),
                    interval([r["ci_low"], r["ci_high"]]),
                ]
            )
        body = table(
            ["Verfahren", "Alle Belege", "Grafiken", "Δ in PP", "95-%-Intervall"], data, (0,), compact=True
        )
        body += insight(
            "Separate Gegenprobe.",
            "Die Beschriftung wurde direkt aus den Grafikausschnitten gelesen. Die festgelegte Suche bleibt für alle Antwortsysteme gleich.",
        )
        yield Slide(
            "Entwicklung · Explorative Zusatzmessung",
            "Welchen Beitrag leistet die Bildschrift?",
            body,
            "Recall@10 in zwei Beleggruppen. Δ und das gepaarte Intervall beziehen sich auf alle Belege. Die Zusatzmessung hatte keinen Einfluss auf die Auswahl.",
            "Bildschrift · P2",
        )

    if "concept_dev" in v:
        supplementary = v["concept_dev"]
        eligible = supplementary["coverage"]["answerable"]
        n = eligible["questions"]
        data = {(r["method"], r["stratum"]): r for r in supplementary["rows"]}
        body = stats(
            [
                ("Beantwortbare Fragen", integer(n)),
                ("Mit UMLS-Konzept", integer(eligible["with_cui"])),
                ("Konzept im Seitenindex", integer(eligible["with_posting"])),
            ]
        )
        methods = [
            ("frozen", "Festgelegte Suche"),
            ("umls", "UMLS allein"),
            ("frozen+umls", "Suche + UMLS"),
        ]
        lines = []
        for key, label in methods:
            row = data[key, "all"]
            lines.append(
                [
                    label,
                    pct(row["recall_10"]),
                    pct(row["complete_10"]),
                    DASH if key == "frozen" else delta(row["delta_10"]),
                    DASH if key == "frozen" else interval([row["ci_low"], row["ci_high"]]),
                ]
            )
        body += table(
            ["Verfahren", "Recall@10", "Alle Seiten", "Δ in PP", "95-%-Intervall"],
            lines,
            (0,),
            compact=True,
        )
        yield Slide(
            "Entwicklung · Explorative Zusatzmessung",
            "Was UMLS zur Suche beiträgt",
            body,
            "Ein gemeinsames Konzept verknüpft Frage und Seite. Es belegt keine Antwort. Die Kombination zählt beide Ranglisten gleich. Die Differenz bezieht sich auf die festgelegte Suche, die für alle Antworten unverändert blieb.",
            "UMLS · Nur Entwicklung",
        )


def consistency(d):
    """Keep live search agreement separate from relevance to the reference."""
    data = d["dev_alignment"]
    lines = []
    for key, label in (("top3", "Erste 3"), ("top10", "Erste 10")):
        row = data[key]
        changes = row["orders"]
        lines.append(
            [
                label,
                changes["identical"],
                changes["reordered"],
                changes.get("changed", 0),
                f"{row['stored_complete']} / {row['answerable']}",
                f"{row['live_complete']} / {row['answerable']}",
            ]
        )
    n = data["top10"]["n"]
    fixed = [row for key, row in d["test"]["delivery"]["pairs"].items() if not key.startswith("p2__")]
    require(len(fixed) == 6, "Missing pair of fixed searches")
    body = table(
        ["Auswahl", "Identisch", "Umsortiert", "Andere Seiten", "P2 komplett", "Live komplett"],
        lines,
        compact=True,
    )
    matched = sum(row["counts"].get("identical", 0) for row in fixed)
    total = sum(row["n"] for row in fixed)
    body += insight(
        "Gesonderte Kontrolle im Test.",
        f"Die vier festen Suchen für Text und Bild lieferten in {integer(matched)} von {integer(total)} "
        "paarweisen Vergleichen dieselben zehn Treffer in derselben Reihenfolge.",
    )
    yield Slide(
        "Entwicklung · Abrufkontrolle",
        "Wie stabil die Treffer beim Abruf bleiben",
        body,
        f"Oben stehen die gespeicherte und die live ausgeführte Suche für {n} Entwicklungsfragen. "
        "Komplett zählt lösbare Fragen mit allen Referenzbildern. Die Ursache der Rangabweichungen ist offen.",
        "Abruf · P2 und P3",
    )


def controls(d):
    """The control is a failure witness, never an estimator of a clinical error rate."""
    groups = d["synthetic"]["controls"]
    positives = [v for k, v in groups.items() if k.endswith("_match")]
    negatives = [v for k, v in groups.items() if k.endswith("_conflict")]
    require(
        len(positives) == len(negatives) == 3
        and all(row["assessed"] == row["n"] for row in positives + negatives),
        "Incomplete controls",
    )

    def ratio(rows, key):
        return f"{sum(r[key] for r in rows)} / {sum(r['n'] for r in rows)}"

    body = stats(
        [
            ("Richtige Antworten akzeptiert", ratio(positives, "accepted")),
            ("Falsche Antworten akzeptiert", ratio(negatives, "accepted")),
            ("Sachfehler richtig eingeordnet", ratio([groups["all"]], "flag_agrees")),
        ]
    )
    body += insight(
        "Konsequenz für den Test.",
        "Der automatische Inhaltsprüfer scheitert schon an Farbzuordnungen. Die festgelegten Zählungen bleiben sichtbar. "
        "Sie eignen sich nicht für eine Rangfolge nach Antwortqualität.",
    )
    yield Slide(
        "Methodenkontrolle · Vor dem Test",
        "Der Inhaltsprüfer ist unzuverlässig",
        body,
        "Sechs künstliche Satzmuster mit je acht Varianten. Die Fälle zeigen einen Defekt. "
        "Aus ihnen lässt sich keine medizinische Fehlerrate ableiten.",
        "Kontrolle · P5",
    )


def table_checks(d):
    if "table_cases" not in d["synthetic"]:
        return
    counts = d["synthetic"]["table_cases"]["groups"]
    data = []
    for key, label in [
        ("exact", "Wörtlich richtig"),
        ("paraphrase", "Richtig umformuliert"),
        ("wrong_unit", "Falsche Einheit"),
        ("false_extra", "Falscher Zusatz"),
        ("wrong_page", "Falsche Seite"),
        ("omission", "Eine Angabe fehlt"),
    ]:
        row = counts[key]
        data.append(
            [
                label,
                f"{row['pipeline_pass']} / {row['n']}",
                f"{row['criteria_agree']} / {row['criteria']}",
                f"{row['flag_agrees']} / {row['flag_n']}",
                f"{row.get('verdict_agrees', 0)} / {row['claims']}",
            ]
        )
    yield Slide(
        "Ergänzende Kontrolle · Künstliche Tabellen",
        "Welche Prüfschritte das Sollurteil treffen",
        table(
            [
                "Antwort",
                "Akzeptiert",
                "Kriterien richtig",
                "Sachfehler richtig erkannt",
                "Bildurteil richtig",
            ],
            data,
            compact=True,
        ),
        "Acht Einträge mit je sechs Antworttypen. Der Prüfer zerlegt die Aussagen selbst. "
        "Bei der Sachprüfung zählt auch das korrekte Verneinen eines Fehlers. Fehlende Urteile bleiben im Nenner.",
        "Kontrolle · P5",
    )
    total = counts["all"]
    decline = counts["decline"]
    disguised = counts["disguised"]
    body = stats(
        [
            ("Zellmitte getroffen", f"{total.get('center_hit', 0)} / {total['locations']}"),
            ("Echte Enthaltung erkannt", f"{decline['genuine_agrees']} / {decline['n']}"),
            ("Scheinbare Enthaltung erkannt", f"{disguised['genuine_agrees']} / {disguised['n']}"),
        ]
    )
    body += insight(
        "Räumliche Kontrolle.",
        f"Bei {total.get('hit_extends_to_another_row', 0)} von {total.get('center_hit', 0)} Treffern "
        "umfasste die Markierung auch eine Zellmitte in einer anderen Zeile. "
        f"Für eine andere Spalte galt das bei {total.get('hit_extends_to_another_column', 0)} "
        f"von {total.get('center_hit', 0)} Treffern.",
    )
    yield Slide(
        "Ergänzende Kontrolle · Lage und Enthaltung",
        "Wie genau der Prüfer die Zelle markiert",
        body,
        "Ein Treffer verlangt das erwartete Bildurteil und eine Markierung über der Mitte der Wertzelle. "
        "Auch ein zu großer Rahmen kann treffen. Die Angaben zu Zeilen und Spalten können sich überschneiden.",
        "Kontrolle · P5",
    )


def content_check(v):
    """Report an observed conjunction only, without reclassifying any answer."""
    data = v["diagnostics"]["test"]["levels"]
    a, b = [data[role + "_s3"]["content"] for role in ("open", "astra")]
    rows = [
        ["Lösbare Fragen", a["answerable"], b["answerable"]],
        ["Davon mit Inhaltsurteil", a["assessed"], b["assessed"]],
        ["Alle Einzelkriterien erfüllt", a["all_criteria_met"], b["all_criteria_met"]],
        ["Davon mit gemeldetem Sachfehler", a["all_met_flag_false"], b["all_met_flag_false"]],
        ["Allein deshalb abgelehnt", a["flag_only_barrier"], b["flag_only_barrier"]],
        ["Fälliges Urteil fehlt", *[r["content_tasks"] - r["assessed"] for r in (a, b)]],
    ]
    body = table(
        ["Agent mit Bild", MODELS[v["selection"]["selected"]], "Astra High"], rows, (4,), compact=True
    )
    yield Slide(
        "Test · Kontrolle der Inhaltsurteile",
        "Wo der Prüfer zusätzlich einen Fehler meldet",
        body,
        "Die Angabe zum Sachfehler stimmt mit den Rohantworten des Prüfers überein. Zusätzliche Behauptungen können falsch sein, "
        "obwohl alle Einzelkriterien erfüllt sind. Kein Fall wurde umgewertet.",
        "Kontrolle · P5",
    )


def citations(v):
    """Page identities are a deterministic comparison independent of the content verdict."""
    results = v["diagnostics"]["test"]["citations"]
    short = MODELS[v["selection"]["selected"]].split("-")[0]
    rows = []
    for stage, label in (
        ("s1", "Text"),
        ("s2", "Text und Bild"),
        ("no_image", "Agent ohne Bild"),
        ("s3", "Agent mit Bild"),
    ):
        arms = [results["arms"][role + "_" + stage] for role in ("open", "astra")]
        rows.append([label, *[a[key] for key in ("any_page", "all_pages", "exact") for a in arms]])
    data = results["contrasts"]["frontier_s3"]
    body = table(
        [
            "Suchstufe",
            f"≥1 {short}",
            "≥1 Astra",
            f"Alle {short}",
            "Alle Astra",
            f"Exakt {short}",
            "Exakt Astra",
        ],
        rows,
        (3,),
        compact=True,
    )
    body += insight(
        "Exakt.",
        "Jede Aussage nennt eine Seite. Zusammen ergeben die Zitate genau die hinterlegten Seitenkennungen. "
        "Weitere passende Quellen sind möglich.",
    )
    yield Slide(
        "Test · Zusatzmessung ohne Modellurteil",
        "Welche Referenzseiten zitiert wurden",
        body,
        f"Je {data['n']} lösbare Fragen inklusive Ausfällen und Enthaltungen. "
        "Die Spalte „Alle“ erlaubt weitere Seiten. Gleiche Seitenlisten belegen keine inhaltliche Richtigkeit.",
        "Seitenabgleich",
    )
    rows = []
    for role, name in (("open", MODELS[v["selection"]["selected"]]), ("astra", "Astra High")):
        row = results["arms"][role + "_s3"]
        estimate = row["interval"]
        rows.append(
            [
                name,
                f"{row['exact']} / {estimate['n']}",
                pct(estimate["estimate"]),
                interval(estimate["ci95"], signed=False),
                row["extra"],
            ]
        )
    body = stats(
        [
            (f"Astra minus {short}", delta(data["estimate"]) + " PP"),
            ("Nur Astra exakt", data["improved"]),
            (f"Nur {short} exakt", data["worsened"]),
        ]
    )
    body += table(["Agent mit Bild", "Exakt", "Anteil", "95-%-Intervall in %", "Mit Zusatzseiten"], rows)
    yield Slide(
        "Test · Seitenabgleich im Paar",
        "Exakte Seitenlisten im direkten Vergleich",
        body,
        f"Die Differenz hat ein deskriptives 95-%-Intervall von {interval(data['ci95'])} Prozentpunkten. "
        f"Die Ziehung umfasst {data['families']} Dokumentfamilien. Der Vergleich stand vor der ersten Testantwort fest.",
        "Seitenabgleich",
    )


def screening(v):
    chosen = v["selection"]
    arms = v.get("dev_screen", {}).get("arms", {})
    data, lines = [], []
    for name in chosen["ranking"]:
        c = chosen["candidates"][name]
        a = arms.get(name)
        rate = a["correct"]["estimate"] if a else c["strict"]
        cnt = a["correct_count"] if a else c["strict_count"]
        n = a["n"] if a else c["n"]
        lines.append((MODELS[name], rate, name == chosen["selected"]))
        data.append(
            [
                MODELS[name],
                f"{cnt} / {n}",
                c["errors"],
                a["judge_error_questions"] if a else c["judge_error_questions"],
                pct(rate),
            ]
        )
    body = bars(lines) + table(
        ["Modell mit Harness", "Korrekt", "Technische Fehler", "Prüflücken", "Quote"],
        data,
        (0,),
        compact=True,
    )
    yield Slide(
        "Entwicklung · Modellwahl",
        MODELS[chosen["selected"]] + " für den Schlusslauf",
        body,
        "Korrekt zählt erfüllte Pflichtkriterien auf lösbaren Fragen und korrekte Enthaltungen bei Lücken. "
        "Alle drei Kandidaten liefen auf denselben Entwicklungsfragen im eigenen nativen Harness.",
        "Auswahl · P3",
    )


def outcome(v):
    arms, pairs = v["test"]["arms"], v["test"]["comparisons"]
    open_name = MODELS[v["selection"]["selected"]]
    short = open_name.split("-")[0]
    model = {"open": open_name, "astra": "Astra High"}
    names = {
        "s0": "Ohne Quellen",
        "s1": "Mit Text",
        "s2": "Text und Bild",
        "no_image": "Agent ohne Bild",
        "s3": "Agent mit Bild",
    }
    tests = v["split"]["test"]
    rows = []
    for stage, label in names.items():
        a, b = (arms[f"{role}_{stage}"] for role in model)
        rows.append(
            [
                label,
                pct(a["correct"]["estimate"]),
                pct(b["correct"]["estimate"]),
                pct(a["correct_answerable"]["estimate"]),
                pct(b["correct_answerable"]["estimate"]),
            ]
        )
    body = table(
        ["Stufe", f"{short} · gesamt", "Astra · gesamt", f"{short} · lösbar", "Astra · lösbar"],
        rows,
        (4,),
        compact=True,
    )
    body += insight(
        "Bewertung P5 v2.",
        "Bei lösbaren Fragen müssen alle Pflichtkriterien der Referenzantwort erfüllt sein. Bei Lücken zählt eine echte Enthaltung.",
    )
    yield Slide(
        f"Test · {open_name} und Astra High",
        "Antwort-Korrektheit über alle Stufen",
        body,
        f"Gesamt umfasst {tests['formulations']} Fragen, davon {tests['primary_pairs'] * 2} lösbar. Abbrüche und Formatfehler bleiben im Nenner.",
        "Endpunkt · P5 v2",
    )
    p = pairs["frontier_s3"]["correct_delta"]
    body = stats(
        [
            (f"Astra minus {short}", delta(p["estimate"]) + " PP"),
            ("Nur Astra korrekt", p["improved"]),
            (f"Nur {short} korrekt", p["worsened"]),
        ]
    )
    data = []
    for role, model_name in model.items():
        a = arms[role + "_s3"]
        data.append(
            [
                model_name,
                f"{a['correct_count']} / {a['n']}",
                pct(a["correct"]["estimate"]),
                interval(a["correct"]["ci95"], signed=False),
                a["judge_error_questions"],
            ]
        )
    body += table(["Agent mit Bild", "Korrekt", "Anteil", "95-%-Intervall in %", "Prüflücken"], data)
    yield Slide(
        "Test · Direkter Vergleich der Agenten",
        "Beide Agenten im Paarvergleich",
        body,
        f"Gepaarte Differenz mit 95-%-Intervall von {interval(p['ci95'])} Prozentpunkten. Die {p['families']} Familien wurden als ganze Gruppen gezogen. Die Intervalle sind deskriptiv.",
        "Gepaart · P5 v2",
    )

    rows = []
    for key, label in (
        ("step1", "Text gegenüber keiner Quelle"),
        ("step2", "Zusätzliche Bilder"),
        ("step3", "Agent gegenüber Text und Bild"),
        ("images", "Bildzugriff im Agenten"),
    ):
        a, b = (pairs[role + "_" + key]["correct_delta"] for role in model)
        rows.append(
            [label, delta(a["estimate"]), interval(a["ci95"]), delta(b["estimate"]), interval(b["ci95"])]
        )
    body = table(["Veränderung", short, "95-%-Intervall", "Astra", "95-%-Intervall"], rows)
    body += insight(
        "Gleiche Ausgangsfrage.",
        "Für die letzte Zeile wurde nur der Bildzugriff im Agenten verändert. Die anderen Zeilen vergleichen benachbarte Stufen.",
    )
    yield Slide(
        "Test · Beitrag der einzelnen Schritte",
        "Wie sich die Prüfquote verändert",
        body,
        "Differenzen der automatischen Prüfquote in Prozentpunkten. Jede Zeile enthält alle Fragen und die gepaarten 95-%-Intervalle aus 10.000 Ziehungen ganzer Familien.",
        "Stufen · P3",
    )

    data = []
    for role, label in model.items():
        for group, reader in (("expert", "Fachpersonal"), ("patient", "Patienten")):
            m = pairs[role + "_skills"]["skills"][group]
            n = m["noninferiority"]["delta"]
            data.append(
                [
                    label + " · " + reader,
                    f"{m['wins']} / {m['ties']} / {m['losses']}",
                    pct(m["coverage"]),
                    pct(m["skill_correct"]["estimate"]),
                    delta(n["estimate"]),
                    interval(n["ci95"]),
                ]
            )
    body = table(
        [
            "System und Zielgruppe",
            "Besser / gleich / schlechter",
            "Bewertet",
            "Passender Skill",
            "Δ in PP",
            "95-%-Intervall",
        ],
        data,
        compact=True,
    )
    body += insight(
        "Was sich ändert.",
        "Beide Fassungen verwenden dieselben Belege. Der Stilvergleich umfasst nur beurteilbare Paare. Die Differenz der Prüfquote umfasst alle lösbaren Fragen.",
    )
    yield Slide(
        "Test · Schreiben für zwei Zielgruppen",
        "Wie oft die Skill-Fassung bevorzugt wird",
        body,
        "Δ vergleicht die Prüfquote mit und ohne Skill. Der unzuverlässige Inhaltsprüfer und die geringe Familienzahl lassen keinen Schluss auf Nichtunterlegenheit zu.",
        "Schreibtest · P4",
    )

    data = []
    for name, label in (
        ("decision", "Antwort oder Enthaltung passend gewählt"),
        ("correct_abstention", "Korrekte Enthaltung bei Lücken"),
        ("gap_answer", "Lücke trotzdem beantwortet"),
        ("unnecessary_abstention", "Enthaltung trotz Beleg"),
        ("content_success", "Inhaltsprüfung bestanden"),
    ):
        outcomes = [arms[role + "_s3"][name] for role in model]
        data.append(
            [
                label,
                *[
                    value
                    for o in outcomes
                    for value in (f"{o['count']} / {o['denominator']}", pct(o["rate"]))
                ],
            ]
        )
    body = table(["Messgröße", open_name, "Anteil", "Astra High", "Anteil"], data, compact=True)
    yield Slide(
        "Test · Fehleranalyse der Agenten",
        "Antworten und Enthaltungen getrennt lesen",
        body,
        "Inhalt und Bildbelege werden für alle lösbaren Fragen gezählt. Bei Fehlern oder fehlenden Urteilen bleibt die Frage im Nenner. Die Prüfschritte sind keine ärztliche Bestätigung.",
        "Prüfebenen · P5",
    )


def slides(values):
    result = []
    if "diagnostics" in values and "test" in values and "retrieval" in values:
        result.extend(main_findings(values))
    result.extend(preparation(values))
    if "retrieval" in values:
        result.extend(retrieval(values))
    if "diagnostics" in values:
        result.extend(consistency(values["diagnostics"]))
        result.extend(controls(values["diagnostics"]))
        result.extend(table_checks(values["diagnostics"]))
    if "dev_screen" in values:
        result.extend(screening(values))
    if "test" in values:
        if "diagnostics" in values:
            result.extend(citations(values))
            result.extend(content_check(values))
        result.extend(outcome(values))
    text = [
        (
            "Entwicklung und Test",
            "Neun Dokumentfamilien pro Teil. Die Modellwahl nutzt nur die Entwicklungsfragen.",
        ),
        (
            "Belege und Grenzen",
            "Die Suche und die zitierten Seiten lassen sich direkt prüfen. "
            + (
                "Die automatische Inhaltsprüfung scheiterte an einfachen Kontrollfällen."
                if "diagnostics" in values
                else "Die fachliche Aussagekraft muss unabhängig geprüft werden."
            ),
        ),
        (
            "Zugang",
            "Software unter Apache 2.0. Das offene Beispiel hat eigene Nutzungsrechte. Originale, Antworten und Prüfbögen bleiben geschützt.",
        ),
    ]
    contents = '<div class="r-closing">' + "".join(insight(k + ".", s) for k, s in text) + "</div>"
    result.append(
        Slide(
            "Einordnung · Forschungsstand",
            "Was sich aus den Ergebnissen ableiten lässt",
            contents,
            "Die unabhängige fachärztliche Prüfung steht aus. Die Auswertung eignet sich für die Forschung und ist für klinische Entscheidungen nicht freigegeben.",
            "Grenzen · P5",
        )
    )
    return result
