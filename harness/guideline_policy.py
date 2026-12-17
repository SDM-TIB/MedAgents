"""Restrict tool access and citations to guideline pages."""

class GuidelineView:
    """The search and read tools share this filter, including direct page lookups."""

    def __init__(self, corpus):
        self.corpus = corpus

    def get_page(self, pid):
        p = self.corpus.get_page(pid)
        return p if p is not None and p.doc_type == "guideline" else None

    def neighbors(self, page, distance):
        # The corpus only returns neighbors in the same document.
        return self.corpus.neighbors(page, distance)


def verified(row, opened):
    if row["status"] == "insufficient":
        return not row["claims"]
    return (
        row["status"] == "answered"
        and bool(row["claims"])
        and not row["pages_unknown"]
        and not row["pages_unseen"]
        and all(c["pages"] and set(c["pages"]) <= opened for c in row["claims"])
    )
