-- CardioCite Corpus Schema (Step 1 / P1)
-- Four-table relational SQLite schema matching the CardioCite specification:
--   families (1:n) -> documents (1:n) -> pages (1:1) -> page_ocr
--
-- Provenance chain:
--   page_id -> image_sha256 / rendered_sha256 -> doc_id -> source_sha256 -> family_id
--
-- Notes:
--   * Built at build/corpus/corpus.sqlite with page_ocr intentionally empty after P1
--     document reconstruction (populated by downstream 3-OCR + VLM merge).
--   * Protected PDFs, page images, and full OCR texts stay strictly local under
--     data/ and build/ (excluded via .gitignore).

PRAGMA foreign_keys = ON;

-- 1. Document families (conservative anti-leakage grouping for Dev/Test split)
CREATE TABLE IF NOT EXISTS families (
    family_id   TEXT PRIMARY KEY CHECK (length(family_id) > 0),
    label       TEXT NOT NULL CHECK (length(label) > 0),
    basis       TEXT NOT NULL CHECK (length(basis) > 0),
    doc_count   INTEGER NOT NULL CHECK (doc_count >= 1),
    page_count  INTEGER NOT NULL CHECK (page_count >= 1),
    rationale   TEXT NOT NULL CHECK (length(rationale) > 0)
);

-- 2. Reconstructed canonical PDFs (split & deduplicated)
CREATE TABLE IF NOT EXISTS documents (
    doc_id                  TEXT PRIMARY KEY CHECK (length(doc_id) = 64),
    family_id               TEXT NOT NULL REFERENCES families(family_id) ON UPDATE CASCADE ON DELETE RESTRICT,
    type                    TEXT NOT NULL CHECK (type IN ('guideline', 'statement', 'patient', 'article', 'other')),
    doc_role                TEXT NOT NULL CHECK (doc_role IN ('main', 'part', 'correction', 'frame')),
    lang                    TEXT NOT NULL CHECK (lang IN ('de', 'en', 'mixed')),
    year                    INTEGER CHECK (year IS NULL OR (year >= 1950 AND year <= 2030)),
    title                   TEXT,
    issuer                  TEXT,
    doi                     TEXT,
    page_count              INTEGER NOT NULL CHECK (page_count >= 1),
    source_sha256           TEXT NOT NULL CHECK (length(source_sha256) = 64),
    source_page_start       INTEGER NOT NULL CHECK (source_page_start >= 1),
    source_page_end         INTEGER NOT NULL CHECK (source_page_end >= source_page_start),
    is_split                INTEGER NOT NULL CHECK (is_split IN (0, 1)),
    pdf_relpath             TEXT NOT NULL CHECK (length(pdf_relpath) > 0),
    duplicate_source_count  INTEGER NOT NULL DEFAULT 0 CHECK (duplicate_source_count >= 0)
);

-- 3. Canonical pages and immutable image / source lineage
CREATE TABLE IF NOT EXISTS pages (
    page_id              TEXT PRIMARY KEY CHECK (length(page_id) > 66),
    doc_id               TEXT NOT NULL REFERENCES documents(doc_id) ON UPDATE CASCADE ON DELETE RESTRICT,
    page_num             INTEGER NOT NULL CHECK (page_num >= 1),
    printed_page         TEXT,
    image_sha256         TEXT NOT NULL CHECK (length(image_sha256) = 64),
    rendered_sha256      TEXT NOT NULL CHECK (length(rendered_sha256) = 64),
    width_px             INTEGER NOT NULL CHECK (width_px > 0),
    height_px            INTEGER NOT NULL CHECK (height_px > 0),
    image_relpath        TEXT NOT NULL CHECK (length(image_relpath) > 0),
    source_sha256        TEXT NOT NULL CHECK (length(source_sha256) = 64),
    source_page_num      INTEGER NOT NULL CHECK (source_page_num >= 1),
    source_page_id       TEXT NOT NULL UNIQUE CHECK (length(source_page_id) > 66),
    source_aliases_json  TEXT NOT NULL DEFAULT '[]'
        CHECK (json_valid(source_aliases_json) AND json_type(source_aliases_json) = 'array'),
    UNIQUE (doc_id, page_num)
);

-- 4. Validated VLM-merged page OCR (empty after P1 reconstruction; populated by OCR/VLM merge)
CREATE TABLE IF NOT EXISTS page_ocr (
    page_id            TEXT PRIMARY KEY REFERENCES pages(page_id) ON UPDATE CASCADE ON DELETE RESTRICT,
    section_path       TEXT NOT NULL DEFAULT '[]'
        CHECK (json_valid(section_path) AND json_type(section_path) = 'array'),
    content_md         TEXT NOT NULL,
    layout_json        TEXT NOT NULL DEFAULT '[]'
        CHECK (json_valid(layout_json) AND json_type(layout_json) = 'array'),
    figures            TEXT NOT NULL DEFAULT '[]'
        CHECK (json_valid(figures) AND json_type(figures) = 'array'),
    ocr_version        TEXT,
    vlm_model          TEXT,
    source_ocr_sha256  TEXT CHECK (source_ocr_sha256 IS NULL OR length(source_ocr_sha256) = 64),
    updated_at         TEXT
);

-- Lookup indexes for retrieval, OCR ingestion, and source lineage resolution
CREATE INDEX IF NOT EXISTS idx_documents_family ON documents(family_id);
CREATE INDEX IF NOT EXISTS idx_documents_source_sha256 ON documents(source_sha256);
CREATE INDEX IF NOT EXISTS idx_documents_type_lang ON documents(type, lang);
CREATE INDEX IF NOT EXISTS idx_pages_doc_page ON pages(doc_id, page_num);
CREATE INDEX IF NOT EXISTS idx_pages_image_sha256 ON pages(image_sha256);
CREATE INDEX IF NOT EXISTS idx_pages_rendered_sha256 ON pages(rendered_sha256);
CREATE INDEX IF NOT EXISTS idx_pages_source_page_id ON pages(source_page_id);
CREATE INDEX IF NOT EXISTS idx_pages_source_sha256 ON pages(source_sha256, source_page_num);
