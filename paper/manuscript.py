"""Produce a local, four-page ACM draft from verified aggregate results.

There is no author or affiliation inference from Git metadata. The two empty
access fields must be replaced with actual approved links before submission.
"""

from __future__ import annotations

from eval.core import require
from retrieval.metrics import SINGLES

from .figures import MODELS
from .typeset import (
    acm_table,
    ci,
    fill,
    method_order,
    p2_label,
    p2_rows,
    rate,
    search,
    split_counts,
    tex,
    value,
)

TITLE = "CardioCite: A Multimodal Agent for Evidence-Grounded Question Answering over Cardiology Guidelines"

FRONT = r"""
\documentclass[sigconf,screen,review]{acmart}
\setcopyright{none}
\settopmatter{printacmref=true}
\acmConference[Resource Track draft]{Resource Track draft}{@@date@@}{Internal review}
\acmBooktitle{Unpublished working draft for author review. No publication or acceptance is implied}
\acmDOI{}
\acmISBN{}
\citestyle{acmnumeric}
\begin{document}
\title[CardioCite]{@@title@@}
\author{Author list pending confirmation}
\affiliation{\institution{Affiliation pending confirmation}\city{}\country{}}
\renewcommand{\shortauthors}{Internal draft}
\begin{abstract}
A relevant page can contain several populations, an exception in a footnote,
or a continuation on a different page. A citation to that page alone tells
a reader little about which assertion it supports. We present CardioCite,
research software for tracing answers to the original images of cardiology
documents. We separate page retrieval from answer generation and ask whether
every claim in an answer has visible support. The study collection contains
@@documents@@ document records and @@images@@ distinct page images. Each of
@@pairs@@ underlying questions has a clinician and a patient wording.
@@result@@
The software records individual decisions, includes technical failures in
the denominator and supports independent review of the proposed evidence.
Clinical calibration remains outstanding.
\end{abstract}
\begin{CCSXML}
<ccs2012>
<concept><concept_id>10002951.10003317</concept_id><concept_desc>Information systems~Information retrieval</concept_desc><concept_significance>500</concept_significance></concept>
</ccs2012>
\end{CCSXML}
\ccsdesc[500]{Information systems~Information retrieval}
\keywords{multimodal retrieval, evidence attribution, document images, question answering}
\maketitle
"""

MOTIVATION = r"""
\section{Introduction}
Suppose an information specialist wants to know why a search system missed
an exception printed below a table. Three things might have happened.
The index might have discarded the relevant layout. The ranker might have
returned the correct page too late. The answering system might have read
the page and omitted the exception. A single answer score cannot tell the
specialist which component to investigate.

CardioCite links a ranked image to its source document, the claims in the
response and the regions that an independent model identified when asked to
check those claims. A retrieval researcher can compare text and page
representations with generation held out. A guideline curator can inspect
an unsupported clause alongside the cited page. A researcher studying
communication can compare two rewrites of the same evidence without changing
the underlying search. These are inspection tasks for research.

\paragraph{Relation to prior work.}
BRINK studies reasoning with incomplete knowledge graphs~\cite{brink}.
We adapt a graph-derived question pool and make the page the object of
evidence review. ALCE distinguishes answer quality from attribution to
cited material~\cite{alce}. Visual document retrieval work such as
ColPali~\cite{colpali} motivates retaining page images. We connect those
ideas through an auditable record of what a system could access, what it
said, and which original regions were used to assess each statement.
The aggregate tables retain a path back to the contributing question IDs.
"""

ARCHITECTURE = r"""
\begin{figure}[t]
\centering
\begingroup\small
\setlength{\fboxsep}{5pt}
\newcommand{\layer}[2]{%
\colorbox[HTML]{F0F5F9}{\parbox{\dimexpr\linewidth-2\fboxsep\relax}{%
\textsf{\textbf{#1}}\hfill #2}}}
\layer{Question}{family, pair, wording and audience}\\[-1pt]
$\downarrow$\quad ranked access to distinct images\\[-1pt]
\layer{Reading}{page ID, original digest and crop}\\[-1pt]
$\downarrow$\quad attribution to a cited page\\[-1pt]
\layer{Response}{claim, proposition and citation}\\[-1pt]
$\downarrow$\quad blinded assessment on original pixels\\[-1pt]
\layer{Audit}{verdict, region and contribution to a cell}
\endgroup
\caption{How to inspect an outcome. A citation connects an assertion
to a page. A separate judgment records the local evidence. The run log
preserves the actual views available to the system.}
\Description{The four layers link question identity and audience to retrieved
images, cited claims, and separately judged visual evidence.}
\label{fig:lineage}
\end{figure}
\paragraph{Inspection workflow.}
Figure~\ref{fig:lineage} illustrates a trace that starts with an aggregate
and returns to the source. A curator selects a cell and a contributing
question in the local report. The trace supplies identifiers and hashes,
including the claim and page coordinates. The curator can then check the
authorized original and the views actually delivered to the generator.
A reference region and a region proposed by a judge serve different
purposes. A reference marks expected evidence during construction. A
judgment records whether the cited page supports a specific statement made
by the system. A geometric overlap by itself resolves neither question.

\paragraph{Public example.}
The open demonstrator makes the coordinate step reproducible on a small
excerpt from Kramer et al.~\cite{example}. Its second passage crosses a
line break. Searching for the default phrase retrieves a single passage
stored as continuous text. Selecting it highlights two separate rectangles
in a crop of $1{,}888 \times 96$ pixels. This illustrates why a single
bounding rectangle could include unrelated words from adjacent lines.
The record stores the PDF digest, the crop in page coordinates and the
rectangles in crop pixels. A reconstruction routine verifies the pixel
digest and the mapping back to the source.
"""

CONSTRUCTION = r"""
\section{From source files to questions}
\subsection{Identity and transcription}
@@pdfs@@ source PDFs contain @@pages@@ page occurrences, including collections
that bundle several works. We split these at recorded boundaries and
retain @@docs@@ catalog records in @@families@@ document families. There are
@@placements@@ page positions but @@images@@ distinct WebP byte strings.
We distinguish the original PDF offset, the position within the work,
the printed label and the image digest. Two records in one family share a
complete sequence of rendered pages. Neither supplies a reference region.
The search scores a repeated image only once.

We apply Chandra OCR 2, MinerU2.5-Pro and PaddleOCR-VL-1.6 to each distinct
image. A page editor (GPT-6.3 Astra, low effort) reconciles the readings
with the image and positioned PDF words. A second pass checks captions and
crop boundaries. Of @@captions@@ figure placements, @@printed@@ keep a
printed caption, @@recovered@@ use a new reading of print and @@generated@@
use a generated description. Generated text serves as a search aid.
Verification uses the original page.

A targeted inspection of @@inspection@@ pages from different documents
found @@material@@ material issue and @@unclear@@ unresolved case at first
review. A material omission involved a continuation panel whose caption
appeared on the preceding page. Four sessions of one model family carried
out the inspection. The selection cannot estimate corpus-wide accuracy.

@@population@@
\subsection{Question construction}
Of 299 supplied, BRINK-derived graph tasks, 188 satisfied the initial
eligibility rules and 156 survived graph checks and consolidation.
We augmented this pool with two-statement tasks and plausible gaps.
A separate pipeline sought questions requiring figure interpretation.
DeepSeek V4.1 Flash drafted two English wordings per task. Filters removed
source clues and screened out answerable tasks solved in the clinician
wording by all three closed-book systems. Two model readers checked the
original pages. Gaps denote relations we could not find in this collection
after checking bilingual aliases, candidate pages and near misses.

Constant direction labels led us to ask for the intervention in 19 of 57
BRINK pairs (Table~\ref{tab:split}). We split by family, keeping paired
wordings together. All documents remained searchable. A local integrity
check parsed both locked splits before the test plan was pinned. It
reported no questions or model outcomes. Only development results
informed selection.
"""

PROCEDURE = r"""
\section{Study design}
\subsection{Choosing the search procedure}
Each development question with positive evidence contributes the fraction
of its required images found in the first ten distinct results. We compare
19 channels. BM25~\cite{bm25} indexes original text and selected English
projections of German units. Two fixed encoders, Nemotron-3.5-Embed-8B and
pplx-embed-v2-late-9b, rank full-page text, ordinary and contextual chunks,
captions, page images and crops. The first uses normalized dense vectors,
the second a token-level late interaction score. We collapse multiple
hits on one image by maximum item score.

We choose the best single channel by mean recall at ten, breaking ties by
complete coverage and reciprocal rank, then preferring original language
and canonical name order. Up to three combinations use reciprocal rank
fusion~\cite{rrf} with a contribution of $1/(60+r)$ at rank $r$.
A combination must improve on the single channel and have a positive
family-bootstrap lower bound at the $0.025/3$ quantile. All decisions
use development data. We freeze one configuration including model revisions
and corpus digests. The same stored vectors serve subsequent searches.
A separate probe of lettering inside figures cannot change the freeze.

\subsection{Systems and writing controls}
On development we compare Qwen4-35B-A3B in Qwen-Agent, Inkling 2 Mini
in the Codex SDK, and LFM3-VL-2B in Pi. The selection criterion is answer
correctness (reference criteria met on answerable questions and genuine abstention on gaps).
success with the image-enabled agent. Ties favor fewer technical failures
and then a fixed order. The frontier reference, GPT-6.3 Astra, uses the
Codex CLI with high reasoning effort. These comparisons concern complete
systems, including harness behavior.

For each selected system we use a closed-book condition (S0), the first
ten OCR pages from a single query (S1), those pages plus the first three
page images (S2), and an agent with up to twelve searches, page inspection
and isolated local computation (S3). A fifth condition removes images from
S3. We allow a single attempt and 900 seconds per question. Two further
conditions rewrite the same S3 claims and citations with or without access
to audience-specific instructions. The seven conditions per system give
fourteen arms. The rewriting step cannot request new pages.

\subsection{What counts as success}
The decision to respond or abstain is evaluated first. On answerable items
we require a complete and correct answer, a faithful decomposition into
atomic statements, a link from each statement to a claim and visible support
for all statements. An independent model family (Gemma 4 26B A4B) checks
content and evidence in separate tasks. The visual check sees the cited
pages without reference boxes, reference answers, system identity or tool
history. A gap requires genuine abstention. Errors, invalid formats, timeouts
and missing judgments needed for success score zero. Language suitability is
measured separately. In particular S0 can earn credit for abstention but
cannot supply the required evidence on a positive item.

We match questions across systems and draw whole document families with
replacement 10,000 times, preserving both wordings and all arms. The
estimand gives each formulation equal weight. With nine families per split,
the percentile intervals are descriptive. The writing protocol requires
at least twenty families per audience for a noninferiority claim.
"""

END = r"""
\section{Access and reproducibility}
The Apache-2.0 software includes a command-line search example, a static
demonstrator, ingestion for separately supplied PDFs, a synthetic study
exercise and a table builder. Running \texttt{python -m demo.export} produces
a local page on which a reader can select a hit and inspect its coordinates
in a licensed abstract. The example uses lexical matching and makes no
generative request. Running \texttt{make check-study} after installing the
locked environment executes the registered sequence on fictional inputs.

For authorized study operators the builder checks the generation and judge
manifests, recalculates the aggregates, and traces a cell through question
and claim identifiers to image hashes and regions. Recorded judgments
permit offline replay. New calls to hosted models may differ. The maintenance
plan versions file inventories, identifier mappings, protocol amendments and
corrections alongside the software. An institution must still accept
long-term stewardship.

\paragraph{Access status of this draft.}
The public release link and live demonstration await approval. The full
collection is access-restricted. The self-contained example demonstrates
the inspection interface on separate material and cannot reproduce the
study estimates by itself.

\section{Ethical use of data and limitations}
The source collection consists of published cardiology documents and a
supplied graph export. The study did not use patient records. Source
copyright and reuse terms vary. We withhold full documents, derived OCR,
traces, embeddings and questions pending rights review. The example has a
separate CC BY 4.0 attribution. No clinician or patient ratings are
reported. Any prospective review requires institutional decisions on
ethics, privacy, permitted images, consent and reviewer independence.

The English questions and the closed-book filter favor specific, difficult
cases. The sampled families neither represent everyday query rates nor cover
all clinical settings. Automatic drafts, reference checks and visual
judgments may share errors. The frontier model family also participated
in page preparation, and a candidate family contributed contextual
prefixes. These dependencies constrain interpretation. The system has no
clinical authorization.

\paragraph{Use of generative systems.}
Generative tools assisted in software development and manuscript drafting.
The study additionally uses model-generated transcriptions, candidate
questions, annotations and ratings as described above. All require author
review before release.
"""

REFERENCES = r"""
\begin{thebibliography}{6}
\bibitem{rrf}
Gordon V. Cormack, Charles L. A. Clarke, and Stefan B\"uttcher.
2009. Reciprocal rank fusion outperforms Condorcet and individual rank
learning methods. In \emph{SIGIR}, 758--759.
\href{https://doi.org/10.1145/1571941.1572114}{doi:10.1145/1571941.1572114}.
\bibitem{colpali}
Manuel Faysse, Hugues Sibille, Tony Wu, Bilel Omrani, Gautier Viaud,
C\'eline Hudelot, and Pierre Colombo. 2025.
ColPali: Efficient document retrieval with vision language models.
In \emph{ICLR}. \href{https://arxiv.org/abs/2407.01449}{arXiv:2407.01449}.
\bibitem{alce}
Tianyu Gao, Howard Yen, Jiatong Yu, and Danqi Chen. 2023.
Enabling large language models to generate text with citations.
In \emph{EMNLP}, 6465--6488.
\href{https://aclanthology.org/2023.emnlp-main.398/}{doi:10.18653/v1/2023.emnlp-main.398}.
\bibitem{example}
Christopher M. Kramer, J\"org Barkhausen, Chiara Bucciarelli-Ducci,
Scott D. Flamm, Raymond J. Kim, and Eike Nagel. 2020.
Standardized cardiovascular magnetic resonance imaging (CMR) protocols:
2020 update. \emph{Journal of Cardiovascular Magnetic Resonance} 22, 17.
\href{https://doi.org/10.1186/s12968-020-00607-1}{doi:10.1186/s12968-020-00607-1}.
\bibitem{bm25}
Stephen Robertson and Hugo Zaragoza. 2009.
The probabilistic relevance framework: BM25 and beyond.
\emph{Foundations and Trends in Information Retrieval} 3, 4, 333--389.
\href{https://doi.org/10.1561/1500000019}{doi:10.1561/1500000019}.
\bibitem{brink}
Dongzhuoran Zhou, Yuqicheng Zhu, Xiaxia Wang, Hongkuan Zhou,
Yuan He, Jiaoyan Chen, Steffen Staab, and Evgeny Kharlamov. 2026.
What breaks knowledge graph based RAG? Benchmarking and empirical
insights into reasoning under incomplete knowledge.
In \emph{EACL}, 2522--2538.
\href{https://aclanthology.org/2026.eacl-long.114/}{doi:10.18653/v1/2026.eacl-long.114}.
\end{thebibliography}
\end{document}
"""


def preparation(data):
    c = data["catalogue"]
    q = data["quality"]
    a = data["captions"]
    tab = acm_table(
        "Underlying questions by source. Every pair contributes two English formulations.",
        "split",
        ["Source or unit", "Dev", "Test", "Total"],
        split_counts(data["split"]),
    )
    return fill(
        CONSTRUCTION,
        pdfs=c["pdfs"],
        pages=f"{c['source_pages']:,}",
        docs=c["documents"],
        families=c["families"],
        images=f"{c['unique_images']:,}",
        placements=f"{c['placements']:,}",
        captions=a["counts"]["placements"],
        printed=a["origins"]["printed"],
        recovered=a["origins"]["recovered"],
        generated=a["origins"]["generated"],
        inspection=q["pages"],
        material=q["verdicts"]["material"],
        unclear=q["verdicts"]["unclear"],
        population=tab,
    )


def abstract_result(data):
    if "test" not in data:
        return r"\textbf{Interim draft.} No locked answer estimates are included in this edition."
    if "diagnostics" in data:
        refs = data["diagnostics"]["test"]["citations"]
        return fill(
            r"""On @@n@@ answerable test items, the open and reference agents cited
exactly the recorded pages on @@open@@ and @@frontier@@ items, respectively.
The content judge failed basic synthetic checks. We cannot infer
answer quality from the automated pass counts.""",
            n=refs["contrasts"]["frontier_s3"]["n"],
            open=refs["arms"]["open_s3"]["exact"],
            frontier=refs["arms"]["astra_s3"]["exact"],
        )
    x, y = (data["test"]["arms"][arm + "_s3"] for arm in ("open", "astra"))
    return fill(
        r"""
On @@total@@ locked formulations, the selected open system and frontier
reference answered correctly or genuinely abstained on @@open@@ and
@@frontier@@ items, respectively. These automated outcomes include failures.""",
        total=x["n"],
        open=x["correct_count"],
        frontier=y["correct_count"],
    )


def results_search(data):
    rows = p2_rows(data)
    methods = method_order(data)
    selected = data["retrieval"]["selected"]
    winner = rows[selected, "all"]
    baseline = winner["reference"]
    display = tex(p2_label(methods, selected))
    table_rows = []
    included = [baseline, *[m for m in methods if m not in SINGLES]]
    for m in included:
        r = rows[m, "all"]
        diff = ci([r["ci_low"], r["ci_high"]], signed=True) if m != baseline else "reference"
        table_rows.append([p2_label(methods, m), value(r["recall_10"]), value(r["complete_10"]), diff])
    table = acm_table(
        "Development search. Mean recall and full coverage at ten in percent. "
        "Intervals give paired differences in recall relative to the single channel in percentage points.",
        "retrieval",
        ["Method", "Recall", "Full", "95% interval"],
        table_rows,
    )
    lineup = " ".join(
        tex(p2_label(methods, m))
        + r" combines "
        + tex(", ".join(search(x) for x in m.split("+")[1:]))
        + "."
        for m in included
        if m != baseline
    )
    selected_text = (
        f"The selected search was {display}."
        if selected == baseline
        else f"The selected search was {display}, a reciprocal rank fusion."
    )
    add = ""
    if "supplement" in data:
        addon = {(r["method"], r["stratum"]): r for r in data["supplement"]}
        row = addon["frozen+lettering", "all"]
        add = fill(
            r"""In an exploratory comparison, adding a BM25 ranking of lettering
read from crops changed overall recall at ten by @@difference@@ percentage points
(95\% interval @@bounds@@). This probe was excluded from selection.""",
            difference=value(row["delta_10"], signed=True),
            bounds=ci([row["ci_low"], row["ci_high"]], signed=True),
        )
    require(selected in included and len(included) <= 4, "Unexpected P2 selection set")
    return fill(
        r"""
\subsection{Development retrieval}
@@table@@
The search comparison covers @@n@@ answerable formulations. Table~\ref{tab:retrieval}
shows the leading single channel and registered combinations. Dense and Late
refer to the two encoders in order of introduction. @@lineup@@
@@selection@@ It retrieved @@recall@@\% of target images on average and
covered \emph{all} required images for @@complete@@\% of the questions.
These are development estimates after selection. @@addon@@
""",
        n=winner["n"],
        table=table,
        lineup=lineup,
        selection=selected_text,
        recall=value(winner["recall_10"]),
        complete=value(winner["complete_10"]),
        addon=add,
    )


def results_selection(data):
    choice = data["selection"]
    arms = data.get("dev_screen", {}).get("arms", {})
    scores = []
    for key in choice["ranking"]:
        a = arms.get(key)
        c = choice["candidates"][key]
        cnt = a["correct_count"] if a else c["strict_count"]
        n = a["n"] if a else c["n"]
        scores.append(f"{tex(MODELS[key])} ({cnt}/{n})")
    return fill(
        r"""
\subsection{Development screen}
In order of selection priority, the correctness counts were @@scores@@.
We carried @@selected@@ forward.
The selected development answers are reused in the full matrix.
""",
        scores=", ".join(scores),
        selected=tex(MODELS[choice["selected"]]),
    )


def qualification(data):
    if "diagnostics" not in data:
        return ""
    d = data["diagnostics"]
    groups = d["synthetic"]["controls"]
    right, wrong = (
        [v for k, v in groups.items() if k.endswith(suffix)] for suffix in ("_match", "_conflict")
    )
    contrast = d["test"]["citations"]["contrasts"]["frontier_s3"]
    table_check = ""
    if "table_cases" in d["synthetic"]:
        counts = d["synthetic"]["table_cases"]["groups"]["all"]
        table_check = fill(
            r"""After test closure, we ran the same judge on two artificial tables
with eight entries and eight response conditions. It matched @@matches@@
of @@claims@@ expected evidence verdicts but agreed with the expected
factual error flag on only @@flags@@ of @@cases@@ content checks.
The repeated conditions limit generalization.""",
            matches=counts["verdict_agrees"],
            claims=counts["claims"],
            flags=counts["flag_agrees"],
            cases=counts["flag_n"],
        )
    return fill(
        r"""\paragraph{Measurement limitation.}
Before test generation, we checked the content judge on six synthetic color
templates with eight variants each. It accepted @@r@@ of @@nr@@ correct
and @@w@@ of @@nw@@ incorrect responses. These controls demonstrate a
failure but cannot estimate a clinical error rate. We retained the original
selection and scores without regrading. @@table_check@@

We specified a separate page comparison before test generation. Every claim
must cite a page and the cited identifiers must match the complete reference
set. Among @@n@@ answerable items including failures, the S3 difference
was @@delta@@ percentage points (frontier minus open, descriptive
95\% interval @@interval@@). Other pages can be valid. Matching identifiers
does not establish entailment.""",
        table_check=table_check,
        r=sum(v["accepted"] for v in right),
        nr=sum(v["n"] for v in right),
        w=sum(v["accepted"] for v in wrong),
        nw=sum(v["n"] for v in wrong),
        n=contrast["n"],
        delta=value(contrast["estimate"], signed=True),
        interval=ci(contrast["ci95"], signed=True),
    )


def results_test(data):
    arms = data["test"]["arms"]
    pairs = data["test"]["comparisons"]
    x, y = arms["open_s3"], arms["astra_s3"]
    paired = pairs["frontier_s3"]["correct_delta"]
    require(
        y["correct_count"] - x["correct_count"] == paired["improved"] - paired["worsened"],
        "Mismatched direction for test contrast",
    )
    cells = []
    for stage, label in [
        ("s0", "S0"),
        ("s1", "S1"),
        ("s2", "S2"),
        ("no_image", "S3, no image"),
        ("s3", "S3"),
    ]:
        first, second = (arms[m + "_" + stage] for m in ("open", "astra"))
        cells.append(
            [
                label,
                value(first["correct"]["estimate"]),
                value(second["correct"]["estimate"]),
                value(first["correct_answerable"]["estimate"]),
                value(second["correct_answerable"]["estimate"]),
            ]
        )
    tab = acm_table(
        "Test answer correctness in percent (P5 v2). A and B denote the selected open system and Astra High. "
        "Positive items require all reference criteria met. All items also include the targeted gaps.",
        "test",
        ["Stage", "A all", "B all", "A positive", "B positive"],
        cells,
    )
    writing = []
    for key, short in [("open", "A"), ("astra", "B")]:
        for group, label in [("expert", "clinician"), ("patient", "patient")]:
            result = pairs[key + "_skills"]["skills"][group]
            diff = result["noninferiority"]["delta"]
            writing.append(
                [
                    short + ", " + label,
                    "/".join(str(result[k]) for k in ("wins", "ties", "losses")),
                    value(result["coverage"]),
                    value(diff["estimate"], signed=True),
                    ci(diff["ci95"], signed=True),
                ]
            )
    style = acm_table(
        "Writing with versus without an audience skill. Wins, ties and losses are conditional "
        "on a usable judgment. Coverage is a percentage. Correctness differences in percentage "
        "points use all answerable items in each reader group.",
        "writing",
        ["System, reader", "W/T/L", "Cov.", "Diff.", "95% interval"],
        writing,
    )
    return fill(
        r"""
\subsection{Locked answer evaluation}
@@qualification@@
@@table@@
Table~\ref{tab:test} reports the prespecified stages. The S3 systems answered
correctly or genuinely abstained on @@open_n@@ and @@ref_n@@ of @@n@@ questions.
The frontier reference alone passed on @@gain@@ and the open system alone on @@loss@@.
The paired difference (frontier minus open) was @@delta@@ percentage
points (descriptive 95\% interval @@interval@@). Correct abstention on gaps
was @@open_gaps@@ and @@ref_gaps@@, respectively. The open and frontier
systems had @@open_missing@@ and @@ref_missing@@ S3 questions with at least
one missing judge result.
@@writing@@
\paragraph{Reader-specific writing.}
Table~\ref{tab:writing} separates the cases a judge could compare from the
whole answerable set. A preference conditional on two valid rewrites
does not measure how often a system produced them. The family count
precludes a positive noninferiority conclusion under the registered rule.
""",
        qualification=qualification(data),
        table=tab,
        open_n=x["correct_count"],
        ref_n=y["correct_count"],
        n=x["n"],
        gain=paired["improved"],
        loss=paired["worsened"],
        delta=value(paired["estimate"], signed=True),
        interval=ci(paired["ci95"], signed=True),
        open_gaps=rate(x["correct_abstention"]),
        ref_gaps=rate(y["correct_abstention"]),
        open_missing=x["judge_error_questions"],
        ref_missing=y["judge_error_questions"],
        writing=style,
    )


def render(data, as_of):
    front = fill(
        FRONT,
        title=TITLE,
        date=as_of.strftime("%d %B %Y"),
        documents=data["catalogue"]["documents"],
        images=f"{data['catalogue']['unique_images']:,}",
        pairs=data["split"]["overall"]["pairs"],
        result=abstract_result(data),
    )
    sections = [front, MOTIVATION, ARCHITECTURE, preparation(data), PROCEDURE]
    if "retrieval" in data:
        sections.extend([r"\section{Results}", results_search(data)])
    if "dev_screen" in data:
        require("retrieval" in data, "Report the primary search before screening")
        sections.append(results_selection(data))
    if "test" in data:
        require("selection" in data, "Test reporting requires a verified selection")
        sections.append(results_test(data))
    sections.extend([END, REFERENCES])
    return "\n\n".join(s.strip() for s in sections) + "\n"
