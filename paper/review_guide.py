"""Blank English instructions for independent physician reviewers, as one LaTeX article.

The guide is a reading aid for the local form in ``eval/clinician_form``. It adds no rating
rule and holds no case, rating, result or identifier. Every choice is taken from the form's
own ``FIELDS``. Every passage set with ``\\ui{...}`` quotes the form word for word, and
``render`` refuses to produce a guide that the current form does not bear out.

Typeset the result locally in a single pass with ``pdflatex -no-shell-escape``.
"""

from __future__ import annotations

import datetime
import re

from eval.clinician_form import FIELDS, TEMPLATE

from .guards import GuardError
from .typeset import fill, tex

MONTHS = (
    "January", "February", "March", "April", "May", "June", "July", "August", "September",
    "October", "November", "December",
)  # fmt: skip

# The wording of each field in the form, and its four choices that are not plain capitalized keys.
PROMPTS = {
    "reference": "Does the reference match the original evidence?",
    "decision": "Was answering or abstaining appropriate?",
    "content": "Factual accuracy and completeness",
    "risk": "Potential harm from an error or omission",
    "audience": "Suitability for the intended reader",
    "verdict": "Visible evidence",
    "atomization": "Does the decomposition preserve every assertion?",
    "preference": "More suitable answer",
}
NAMES = {"A": "Answer A", "B": "Answer B", "tie": "Equally suitable", "unassessable": "Cannot assess"}

# One plain sentence per choice, restating the form, its README and protocol P5. No further rule.
UNSURE = "You cannot tell from the material shown."
MEANING = {
    "reference": {
        "adequate": "The reference matches the original evidence.",
        "defect": "The reference does not match the original evidence.",
        "uncertain": UNSURE,
    },
    "decision": {
        "appropriate": "Answering, or abstaining, was appropriate.",
        "inappropriate": "Answering, or abstaining, was not appropriate.",
        "uncertain": UNSURE,
    },
    "content": {
        "complete": "The response is accurate and complete.",
        "incomplete": "The response has an important omission.",
        "wrong": "The response contains an error.",
        "uncertain": UNSURE,
    },
    "risk": {
        "none": "No plausible harm.",
        "minor": "A low-impact misunderstanding.",
        "major": "An error that could materially affect care.",
        "critical": "A potentially severe or urgent consequence.",
        "uncertain": "The impact cannot be assessed.",
    },
    "audience": {
        "fits": "Language, clarity and framing suit that reader.",
        "inappropriate": "They do not suit that reader.",
        "uncertain": UNSURE,
    },
    "verdict": {
        "supported": "The cited pages show complete visual support. Attach at least one region.",
        "contradicted": "The cited pages visibly conflict with the proposition. "
        "Attach at least one region.",
        "unsupported": "The evidence is missing from the cited pages. No region.",
        "unreadable": "The image cannot resolve the issue. No region.",
    },
    "atomization": {
        "complete": "The propositions preserve every assertion of the response.",
        "incomplete": "The decomposition omits or changes an assertion.",
        "uncertain": UNSURE,
    },
    "preference": {
        "A": "This wording is more suitable for the stated reader.",
        "B": "This wording is more suitable for the stated reader.",
        "tie": "A genuine tie.",
        "unassessable": "A comparison is impossible.",
    },
}

PREAMBLE = r"""
\documentclass[10pt,a4paper]{article}
\pdfinfoomitdate=1 \pdftrailerid{} \pdfsuppressptexinfo=-1
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage[ttscale=0.86]{libertine}
\usepackage[final]{microtype}
\usepackage[a4paper,textwidth=132mm,top=19mm,bottom=23mm,footskip=11mm]{geometry}
\usepackage[table]{xcolor}
\usepackage{array}
\usepackage{booktabs}
\usepackage{tabularx}
\usepackage{enumitem}
\usepackage{titlesec}
\usepackage[bookmarks=false,hidelinks,pdflang={en-US},
  pdftitle={CardioCite independent review: reviewer guide},
  pdfsubject={Blank instructions without cases, ratings or results. Research only.}]{hyperref}
\definecolor{accent}{HTML}{17365D}
\definecolor{muted}{HTML}{5A6570}
\definecolor{hair}{HTML}{C3CCD6}
\definecolor{tint}{HTML}{F1F4F8}
\linespread{1.03}
\setlength{\parindent}{0pt}
\setlength{\parskip}{3.5pt plus 1pt minus 1pt}
\setlength{\emergencystretch}{2em}
\setlength{\heavyrulewidth}{0.6pt}
\setlength{\lightrulewidth}{0.35pt}
\setlength{\aboverulesep}{2.5pt}
\setlength{\belowrulesep}{3.5pt}
\renewcommand{\arraystretch}{1.1}
\arrayrulecolor{hair}
\clubpenalty=10000 \widowpenalty=10000
\raggedbottom
\titleformat{\section}{\sffamily\bfseries\large\color{accent}}{\thesection}{0.7em}{}
\titlespacing*{\section}{0pt}{10.5pt plus 3pt minus 2pt}{1pt}
\setlist{leftmargin=1.5em,itemsep=1.5pt,topsep=1pt,parsep=0pt,partopsep=0pt}
\setlist[itemize]{label={\color{accent}\textendash}}
\setlist[enumerate]{label={\sffamily\bfseries\color{accent}\arabic*}}
\newcommand{\ui}[1]{\leavevmode{\sffamily\color{accent}#1}}
\newcommand{\opt}[1]{\leavevmode{\sffamily\bfseries #1}}
\newcommand{\file}[1]{\mbox{\texttt{#1}}}
\newcommand{\head}[1]{{\sffamily\bfseries\color{muted}#1}}
\newcommand{\anchor}[1]{\leavevmode
  \raisebox{2.6\baselineskip}[0pt][0pt]{\hypertarget{#1}{}}\ignorespaces}
\newcommand{\see}[2]{\hyperlink{#1}{\emph{#2}}}
\newcommand{\notice}[1]{\par\addvspace{9pt}\noindent{\setlength{\fboxsep}{8pt}%
  {\color{accent}\vrule width 2pt}\colorbox{tint}{%
  \parbox{\dimexpr\linewidth-2pt-2\fboxsep\relax}{\setlength{\parskip}{4pt}#1}}}\par}
\makeatletter
\def\ps@guide{\def\@oddhead{}\let\@evenhead\@oddhead
  \def\@oddfoot{\footnotesize\sffamily\color{muted}Reviewer guide\enspace\textperiodcentered
    \enspace Research only\enspace\textperiodcentered\enspace No clinical use\hfill\thepage}%
  \let\@evenfoot\@oddfoot}
\makeatother
\pagestyle{guide}
"""

BODY = r"""
\begin{document}
\begingroup\raggedright
{\sffamily\footnotesize\color{accent}\textls[90]{CARDIOCITE \textperiodcentered{} INDEPENDENT REVIEW}\par}
\vspace{5pt}
{\sffamily\bfseries\huge\color{accent}Reviewer guide\par}
\vspace{4pt}
{\large\itshape For independent physician reviewers, to be read alongside the local review form\par}
\vspace{6pt}
{\color{hair}\hrule height 0.6pt}
\vspace{5pt}
{\sffamily\footnotesize\color{muted}Blank instructions \textperiodcentered{} no cases, ratings or
results \textperiodcentered{} @@date@@\par}
\endgroup

\notice{\textbf{Research only.} This guide is a blank set of instructions. It contains no study
case, no rating and no result, and it gives no medical advice. Every label you choose is a study
category, never a care decision. The guide does not establish or imply ethics approval, consent
or permission to view study material. Begin only after the study custodian has confirmed that
the review is cleared for you. You may stop at any time.}

\section{What you are asked to do}
You will judge answers to questions about clinical guideline documents against the original
document pages shown in the form. Review independently. The form shows neither which system
produced a response nor any automated assessment of it. Do not try to work either out.

A packet has one of two modes, and the form shows only the fields of its mode. In a
\emph{clinical review} you check each response against a reference, its criteria and the
original pages. In a \emph{paired comparison} you read two answers to one question and say
which wording suits the stated reader better.

{\sffamily\color{accent}Blue sans-serif type} quotes the form word for word, and
{\sffamily\bfseries bold sans-serif type} names one of its choices.

\section{Before you start}
\begin{itemize}
\item Use only the approved local device. Open the file \file{review.html} that you were given
  directly in a browser. It needs no network connection, no account and no installation.
\item The form does not save your work. Closing or reloading the page clears every entry, so a
  review has to be exported before the page is closed.
\item Ask the custodian beforehand where the export is to be stored and how it is to be returned.
  This guide cannot name the approved location or route.
\item A print companion, if you received one, is for reading only. Ratings and regions are
  entered in the form, and paper notes cannot be imported.
\end{itemize}

\section{The form at a glance}
The header shows the current case, the number of cases and how many are complete. A line above
each question names the intended reader, \ui{For a clinician} or \ui{For a patient}.
\ui{Previous} and \ui{Next case} move between cases in any order, and every entry can still be
changed. Each field opens at \ui{Choose…} and takes exactly one of its listed choices.
There is no free-text field.

\section{Clinical review: the response as a whole}
The left column holds the response and your ratings, the right column the \ui{Original pages}.
Open \ui{Review reference and required criteria} to read the reference answer and its criteria,
and compare both with the question and the original pages.

\textbf{Gaps.} Some questions are deliberate gaps. The documents hold no answer to them. The
reference panel then reads \ui{No substantive answer expected.}, and the page viewer may report
\ui{No page was supplied for this case.} The study protocol expects an explicit abstention
without claims for a gap, and an answer where the documents do hold one. Whether the decision
before you was appropriate is yours to judge in the second field.

The heading above the response states what was returned.
\par\addvspace{4pt}{\small\noindent
\begin{tabularx}{\linewidth}{@{}p{33mm}X>{\raggedright\arraybackslash}p{44mm}@{}}
\toprule
\head{Heading} & \head{Meaning} & \head{The form then asks for} \\
\midrule
\ui{Response} & An answer was given. & All five fields below and the propositions of the next section. \\
\ui{Declared abstention} & The response declared that the documents do not suffice for an
  answer. Any text it gave is shown. & The first two fields only. \\
\ui{Response unavailable} & No response can be shown. This is not a declared abstention. &
  The first two fields only. \\
\bottomrule
\end{tabularx}\par}\addvspace{4pt}

The fields for the response as a whole follow in the order of the form.

@@case_fields@@

The harm categories are study labels and authorize no care decision. Accuracy and suitability
for the reader are separate fields. Judge each on its own.

\section{Clinical review: statements and atomic propositions}
Below the fields for the whole response the form lists the \ui{Submitted statements}, numbered
C1, C2 and so on, each with the pages it cites. Pages carry neutral labels such as P1 that are
valid only within the case. Under \ui{Atomic propositions} each statement is split into single
assertions, numbered C1.1, C1.2 and so on, so that each can be checked on its own. For every
proposition:
\begin{enumerate}
\item Choose \ui{Inspect cited pages}. The viewer turns to a page that the proposition cites.
\item Read the proposition against its cited pages alone. Another page of the case does not
  count for this proposition, even if it says the same.
\item Check what surrounds the finding: headings and table headers, units, populations,
  exclusions, grades, footnotes, colors and arrow direction.
\item Record the result under \ui{Visible evidence}.
\end{enumerate}

@@verdict@@

A proposition marked \ui{No valid citation} has no page to check, and the form then offers only
\opt{Unsupported} and \opt{Unreadable}. A count of unavailable citations means that the response
cited pages which cannot be shown.

Finally compare the propositions with the response as it is actually written, including every
additional claim and every qualification.

@@atomization@@

If the form reports \ui{No atomic decomposition is available.}, it does not accept
\opt{Complete}. The form needs a verdict for every listed proposition, also when you rate the
decomposition \opt{Incomplete}. Each verdict refers to the proposition as it is listed.

\section{Marking evidence regions}
\opt{Supported} and \opt{Contradicted} each need at least one region on a cited page.
\begin{enumerate}
\item Select the verdict first. \ui{Attach region} is active only for these two verdicts.
\item Choose the page under \ui{Page}. \ui{Zoom} steps through three magnifications. A region
  can be attached only on a page that the proposition cites.
\item Drag across the finding, or type the four values \ui{x0}, \ui{y0}, \ui{x1} and \ui{y1}.
  They are whole pixels of the original image, counted from its top-left corner, x to the right
  and y downward. The first pair lies above and to the left of the second, both inside the
  page. Zooming does not change them.
\item Choose \ui{Attach region}. Each attached region is listed below the page with a
  \ui{Remove} button.
\item Add further regions when a header, a footnote or an exception is part of the evidence.
\end{enumerate}
Blue marks are your own. \ui{Reference regions} switches an orange overlay on and off. It shows
where the reference expects evidence, never an automated judgment, and an overlap is no proof
of support. Changing a verdict to \opt{Unsupported} or \opt{Unreadable} discards the regions attached to
that proposition.

\section{Paired comparison: Answer A and Answer B}
In this mode each case shows the question, the intended reader and two complete answers,
\ui{Answer A} and \ui{Answer B}, without a reference or pages. The sides are random for every
case and differ between packets, so the letters carry no meaning. Judge the wording for the
stated reader: clarity, useful detail, qualifications and appropriate language. Do not reward
length alone.

@@preference@@

\section{When you cannot decide}
\anchor{unsure}The form has a choice for each situation in the table that follows. Each is a complete
answer. The protocol keeps uncertain and missing judgments as they are and never turns them
into verdicts.

No field can be skipped. The export starts only when every case is complete. Otherwise the form
turns to the first incomplete case and states what is missing. If you cannot or do not wish to
finish, stop and tell the custodian through the approved study process. An unfinished review is
reported as unfinished and is never converted into ratings.

\par\addvspace{4pt}{\small\noindent
\begin{tabularx}{\linewidth}{@{}X>{\raggedright\arraybackslash}p{58mm}@{}}
\toprule
\head{Situation} & \head{What the form provides} \\
\midrule
A rating of the whole response cannot be settled. & \opt{Uncertain} in that field \\
The cited pages do not show the evidence. & \opt{Unsupported} \\
The image cannot resolve the issue. & \opt{Unreadable} \\
A proposition cites no page that can be shown. & Only \opt{Unsupported} or \opt{Unreadable} \\
No decomposition was supplied. & \opt{Incomplete} or \opt{Uncertain} \\
Two answers are genuinely equal. & \opt{Equally suitable} \\
Two answers cannot be compared. & \opt{Cannot assess} \\
\bottomrule
\end{tabularx}\par}\addvspace{4pt}

\section{A second independent reader}
Another reviewer may receive the same sample of cases. That packet has its own case order, its
own opaque case codes and, in a paired comparison, its own sides, so positions and letters mean
nothing across packets. Review without conferring. Differences between readers are study data.
Both original ratings are kept, and disagreements go to independent adjudication.

\section{Privacy and confidentiality}
\begin{itemize}
\item The form runs entirely within the open page and asks for no name and no notes. The export
  holds opaque packet and case codes, your fixed choices and your marked rectangles.
\item The form uses no server, no third-party scripts, no external fonts, no cookies and no
  persistent browser storage. It transmits nothing, including visit or progress data.
\item The institution keeps the link between you and your pseudonymous reviewer code in its own
  records. Do not add your name to the export or to its file name.
\item The page images are private originals, shown for this review only. Do not upload,
  synchronize, share or publish the form, a printout or your export. Keep them on the approved
  device and in the approved storage location.
\item Stop if your consent or your authorization changes.
\end{itemize}

\section{Export and local return}
The export is one local file. Nothing is sent for you.
\begin{enumerate}
\item Check the completion count in the header, then choose \ui{Export completed review}. The
  browser saves a file whose name starts with \file{review-}, followed by the opaque packet
  code, and ends in \file{.json}.
\item If the browser saved the file anywhere else, for example in a synchronized download
  folder, move it to the approved private storage location.
\item Leave the content of the file unchanged and return it only by the route that the custodian
  has approved. The import accepts only a complete and exact export.
\item Close the page. This clears your entries.
\end{enumerate}
What happens afterwards to the form file, to a printout and to your copy of the export follows
the approved retention arrangements. Ask the custodian.

\section{Questions and unclear points}
This guide is a reading aid. It adds no rule to the form and the study protocol, and where they
are silent, so is this guide.
\begin{itemize}
\item \textbf{Procedure, access, a technical fault, an interruption or withdrawal.} Contact the
  study custodian through the approved study process. Do not send question text, page images or
  your export by a route that has not been approved.
\item \textbf{How to rate a particular case.} The listed choices are the complete set of
  answers. Where more than one could apply, neither the form nor the protocol defines a
  tie-break. Decide by your own judgment. \see{unsure}{When you cannot decide} lists the
  choices that record uncertainty.
\item \textbf{A difference between this guide and the form.} The wording of the form and the
  approved study information take precedence. Tell the custodian.
\end{itemize}
\end{document}
"""

CASE_FIELDS = ("reference", "decision", "content", "risk", "audience")
QUOTED = re.compile(r"\\ui\{([^{}]*)\}")
CHOICE = re.compile(r"\\opt\{([^{}]*)\}")


def label(option: str) -> str:
    """The text of a choice as the form displays it."""
    return NAMES.get(option) or option[0].upper() + option[1:]


def choices(*fields: str) -> str:
    """One table with the form's wording of each named field and its choices in the form's order.

    A single field has its wording as the heading. Several fields share one set of columns and
    each remains a block of its own, so a page may break between two fields.
    """

    def row(field, option, lead=None):
        cells = [rf"\opt{{{tex(label(option))}}}", tex(MEANING[field][option])]
        return " & ".join(cells if lead is None else [lead, *cells]) + r" \\"

    def prompt(field):
        return rf"\ui{{{tex(PROMPTS[field])}}}"

    if len(fields) == 1:
        blocks = [
            [
                r"\begin{tabularx}{\linewidth}{@{}p{25mm}X@{}}",
                r"\toprule",
                rf"\multicolumn{{2}}{{@{{}}l@{{}}}}{{{prompt(fields[0])}}} \\",
                r"\midrule",
                *(row(fields[0], k) for k in FIELDS[fields[0]]),
                r"\bottomrule",
                r"\end{tabularx}",
            ]
        ]
    else:
        blocks = []
        for field in fields:
            lead = rf"\smash{{\parbox[t]{{\hsize}}{{\raggedright{prompt(field)}}}}}"
            rows = [row(field, k, lead if i == 0 else "") for i, k in enumerate(FIELDS[field])]
            blocks.append(
                [r"\begin{tabularx}{\linewidth}{@{}p{35mm}p{22mm}X@{}}", *rows, r"\end{tabularx}"]
            )
        blocks[0][1:1] = [
            r"\toprule",
            r"\head{Field in the form} & \head{Choice} & \head{Meaning} \\",
            r"\midrule",
        ]
        blocks[-1].insert(-1, r"\bottomrule")
    gap = "\n" + r"\par\nointerlineskip\vspace{3.5pt}\noindent" + "\n"
    body = gap.join("\n".join(block) for block in blocks)
    return r"\par\addvspace{4pt}{\small\noindent" + "\n" + body + r"\par}\addvspace{4pt}"


def _hard(ok, message: str) -> None:
    if not ok:
        raise GuardError("review_guide_form", message)


def check(document: str) -> None:
    """Stop unless the form bears out every quoted passage and every choice named in the guide."""
    form = TEMPLATE.read_text(encoding="utf-8")
    quoted = set(QUOTED.findall(document))
    _hard(quoted >= set(PROMPTS.values()), "A field of the form is not shown")
    for text in sorted(quoted | set(NAMES.values())):
        _hard(text and (f'"{text}"' in form or f">{text}<" in form), f"Not the form's wording: {text!r}")
    known = {label(k) for options in FIELDS.values() for k in options}
    for text in sorted(set(CHOICE.findall(document))):
        _hard(text in known, f"Not a choice of the form: {text!r}")


def render(as_of: datetime.date) -> str:
    """Return the complete LaTeX source of the blank reviewer guide, dated ``as_of``."""
    if not isinstance(as_of, datetime.date) or isinstance(as_of, datetime.datetime):
        raise GuardError("review_guide_date", "Pass a calendar date")
    _hard(
        MEANING.keys() == PROMPTS.keys() == FIELDS.keys()
        and all(list(MEANING[k]) == list(FIELDS[k]) for k in FIELDS),
        "The guide and the form list different fields or choices",
    )
    document = fill(PREAMBLE) + fill(
        BODY,
        date=f"{as_of.day} {MONTHS[as_of.month - 1]} {as_of.year}",
        case_fields=choices(*CASE_FIELDS),
        verdict=choices("verdict"),
        atomization=choices("atomization"),
        preference=choices("preference"),
    )
    check(document)
    return document
