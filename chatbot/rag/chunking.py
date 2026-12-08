"""Split markdown policy documents into retrieval chunks.

Strategy: split on headings (keeping the heading path, e.g. "Return & Refund Policy > Refunds"),
then pack paragraphs into chunks of at most `max_tokens`, carrying `overlap_tokens` of the
previous chunk's tail into the next so a fact split across a boundary is still findable.
Tokens are estimated as characters / 4, which is close enough for sizing.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


def est_tokens(text: str) -> int:
    return max(1, len(text) // 4)


@dataclass
class Chunk:
    id: str
    doc_id: str
    doc_title: str
    heading: str
    text: str
    context: str = ""  # Filled in by contextual retrieval
    hash: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def indexed_text(self) -> str:
        """What embeddings and BM25 see: situating context + heading + chunk."""
        parts = [self.context, f"{self.doc_title} > {self.heading}" if self.heading else self.doc_title,
                 self.text]
        return "\n\n".join(p for p in parts if p)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Chunk":
        return cls(**d)


@dataclass
class Document:
    doc_id: str
    title: str
    text: str
    path: str = ""


def load_documents(folder: str | Path) -> list[Document]:
    docs = []
    for path in sorted(Path(folder).glob("*.md")):
        text = path.read_text(encoding="utf-8")
        title = path.stem.replace("_", " ").title()
        for line in text.splitlines():
            m = HEADING.match(line)
            if m and len(m.group(1)) == 1:
                title = m.group(2).strip()
                break
        docs.append(Document(doc_id=path.stem, title=title, text=text, path=str(path)))
    return docs


def _sections(text: str) -> list[tuple[list[str], str]]:
    """[(heading_path, body)], splitting on every heading level."""
    out: list[tuple[list[str], str]] = []
    path: list[tuple[int, str]] = []
    buf: list[str] = []

    def flush():
        body = "\n".join(buf).strip()
        if body:
            out.append(([h for _, h in path], body))
        buf.clear()

    for line in text.splitlines():
        m = HEADING.match(line)
        if m:
            flush()
            level, title = len(m.group(1)), m.group(2).strip()
            path = [(lvl, h) for lvl, h in path if lvl < level] + [(level, title)]
        else:
            buf.append(line)
    flush()
    return out


def _split_long(paragraph: str, max_chars: int) -> list[str]:
    if len(paragraph) <= max_chars:
        return [paragraph]
    sentences = re.split(r"(?<=[.!?])\s+", paragraph)
    pieces, cur = [], ""
    for s in sentences:
        while len(s) > max_chars:  # A single huge sentence: hard cut
            pieces.append(s[:max_chars])
            s = s[max_chars:]
        if cur and len(cur) + len(s) + 1 > max_chars:
            pieces.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        pieces.append(cur)
    return pieces


def _tail(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    cut = text[-max_chars:]
    space = cut.find(" ")
    return cut[space + 1:] if 0 <= space < 40 else cut


def chunk_document(doc: Document, max_tokens: int = 400, overlap_tokens: int = 60) -> list[Chunk]:
    max_chars, overlap_chars = max_tokens * 4, overlap_tokens * 4
    chunks: list[Chunk] = []
    for heading_path, body in _sections(doc.text):
        # The document title (level-1 heading) is already on every chunk.
        heads = heading_path[1:] if heading_path and heading_path[0] == doc.title else heading_path
        heading = " > ".join(heads)
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        pieces: list[str] = []
        for p in paragraphs:
            pieces.extend(_split_long(p, max_chars))

        cur = ""
        for piece in pieces:
            if cur and len(cur) + len(piece) + 2 > max_chars:
                chunks.append(_make(doc, heading, cur, len(chunks)))
                overlap = _tail(cur, overlap_chars) if overlap_chars else ""
                cur = f"{overlap}\n\n{piece}" if overlap else piece
            else:
                cur = f"{cur}\n\n{piece}" if cur else piece
        if cur:
            chunks.append(_make(doc, heading, cur, len(chunks)))
    return chunks


def _make(doc: Document, heading: str, text: str, n: int) -> Chunk:
    digest = hashlib.sha256(f"{doc.doc_id}\n{heading}\n{text}".encode()).hexdigest()[:16]
    return Chunk(id=f"{doc.doc_id}:{n}", doc_id=doc.doc_id, doc_title=doc.title, heading=heading,
                 text=text, hash=digest)


def chunk_documents(docs: list[Document], max_tokens: int = 400, overlap_tokens: int = 60) -> list[Chunk]:
    out: list[Chunk] = []
    for d in docs:
        out.extend(chunk_document(d, max_tokens, overlap_tokens))
    return out
