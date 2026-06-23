import re
from dataclasses import dataclass

from config import DATASET_DIR

GARBLED_RATIO_THRESHOLD = 0.05
MIN_CONTENT_CHARS = 100
EXTRACTION_MAX_CHARS = 6000

_FIELD_RE = re.compile(
    r"Query:\s*(?P<query>.*?)\n"
    r"Title:\s*(?P<title>.*?)\n"
    r"Link:\s*(?P<link>.*?)\n"
    r"Snippet:\s*(?P<snippet>.*?)\n\n"
    r"Full Content:\s*\n(?P<content>.*)",
    re.DOTALL,
)


@dataclass
class Doc:
    doc_id: str
    query: str
    title: str
    link: str
    snippet: str
    content: str

    @property
    def extraction_text(self) -> str:
        """Title + snippet + (truncated) body, used as input to the LLM extractor.

        Title/snippet are included because some scraped pages are paywalled or
        otherwise junk (e.g. subscription prompts) and only the search snippet
        carries real information for those.
        """
        text = f"Title: {self.title}\nSnippet: {self.snippet}\nContent: {self.content}"
        return text[:EXTRACTION_MAX_CHARS]


def _non_printable_ratio(text: str) -> float:
    if not text:
        return 0.0
    bad = sum(1 for c in text if ord(c) > 1000 or (ord(c) < 9))
    return bad / len(text)


def parse_doc(path) -> Doc | None:
    raw = path.read_text(encoding="utf-8", errors="replace")
    m = _FIELD_RE.search(raw)
    if not m:
        return None
    content = m.group("content").strip()
    return Doc(
        doc_id=path.stem,
        query=m.group("query").strip(),
        title=m.group("title").strip(),
        link=m.group("link").strip(),
        snippet=m.group("snippet").strip(),
        content=content,
    )


def load_corpus() -> list[Doc]:
    """Parse every doc_*.txt and drop garbled (PDF-decode-failure) or empty docs."""
    docs = []
    dropped = []
    for path in sorted(DATASET_DIR.glob("doc_*.txt"), key=lambda p: int(re.search(r"\d+", p.stem).group())):
        doc = parse_doc(path)
        if doc is None:
            dropped.append((path.stem, "unparsable"))
            continue
        if len(doc.content) < MIN_CONTENT_CHARS:
            dropped.append((doc.doc_id, "too_short"))
            continue
        if _non_printable_ratio(doc.content) > GARBLED_RATIO_THRESHOLD:
            dropped.append((doc.doc_id, "garbled"))
            continue
        docs.append(doc)
    if dropped:
        print(f"[preprocess] dropped {len(dropped)} docs: {dropped}")
    print(f"[preprocess] loaded {len(docs)} usable docs")
    return docs


if __name__ == "__main__":
    load_corpus()
