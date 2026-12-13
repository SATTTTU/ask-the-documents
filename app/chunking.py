"""Split the help-centre markdown files into small, self-contained chunks.

The documents are short and strongly structured with ``##`` headings.  Splitting
on those headings keeps each policy topic together (for example the whole
"Standard delivery" section) instead of cutting sentences at a fixed character
count.  Long sections are further split on paragraph boundaries so a chunk stays
small enough to embed accurately, while tables are never broken.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

MAX_CHUNK_CHARS = 1200
MERGE_SMALL_CHARS = 650
MIN_PREAMBLE_CHARS = 40

_ITALIC_META = re.compile(r"^\*.*\*$")
_WHITESPACE = re.compile(r"[ \t]+")


@dataclass(frozen=True)
class Chunk:
    document: str
    title: str
    heading: str
    text: str

    @property
    def embed_text(self) -> str:
        # The document title and heading add context that the bare paragraph may
        # be missing ("9:30 to 19:00" makes little sense without "opening hours").
        return f"{self.title}\n{self.heading}\n{self.text}".strip()


def _is_meta(line: str) -> bool:
    stripped = line.strip()
    return bool(stripped) and bool(_ITALIC_META.match(stripped))


def _split_sections(markdown: str) -> tuple[str, list[tuple[str, str]]]:
    """Return the document title and a list of (``##`` heading, body) sections."""
    title = ""
    sections: list[tuple[str, list[str]]] = [("", [])]
    for line in markdown.splitlines():
        if line.startswith("# ") and not title:
            title = line[2:].strip()
            continue
        if line.startswith("## "):
            sections.append((line[3:].strip(), []))
            continue
        sections[-1][1].append(line)

    cleaned: list[tuple[str, str]] = []
    for heading, lines in sections:
        body_lines = [line for line in lines if not _is_meta(line)]
        body = "\n".join(body_lines).strip()
        if not body:
            continue
        if not heading:
            # An introduction that is not under a heading. Skip the short
            # "fictional company" disclaimer that sits above every document.
            if len(body) < MIN_PREAMBLE_CHARS:
                continue
            heading = "Introduction"
        cleaned.append((heading, body))
    return title, cleaned


def _split_blocks(body: str) -> list[tuple[str, str]]:
    """Split a section body into (sub-heading, text) blocks on ``###`` lines.

    A ``###`` heading stays with the text that follows it, so a sub-section is
    never separated from its content.
    """
    blocks: list[tuple[str, str]] = []
    sub = ""
    lines: list[str] = []

    def flush() -> None:
        nonlocal sub, lines
        text = "\n".join(lines).strip()
        if sub or text:
            blocks.append((sub, text))
        sub, lines = "", []

    for line in body.splitlines():
        if line.startswith("### "):
            flush()
            sub = line[4:].strip()
            continue
        lines.append(line)
    flush()
    return [(heading, text) for heading, text in blocks if text.strip()]


def _pack_section(
    parent: str, blocks: list[tuple[str, str]], limit: int
) -> list[tuple[str, str]]:
    """Merge sub-section blocks into ~``limit`` character groups.

    Returns (heading, passage) pairs. Merging keeps the number of embedding
    requests low (the free tier allows 100 per minute) without cutting a table
    or leaving a heading on its own.
    """
    groups: list[list[tuple[str, str]]] = []
    current: list[tuple[str, str]] = []
    size = 0

    for sub, body in blocks:
        block_size = len(body) + len(sub) + 8
        if block_size > limit:
            if current:
                groups.append(current)
                current, size = [], 0
            pieces = _merge_paragraphs(
                _split_paragraphs(body), max(200, limit - len(sub) - 10)
            )
            groups.extend([[(sub, piece)]] for piece in pieces)
            continue
        if current and size + block_size + 4 > limit:
            groups.append(current)
            current, size = [], 0
        current.append((sub, body))
        size += block_size + 4
    if current:
        groups.append(current)

    packed: list[tuple[str, str]] = []
    for group in groups:
        if len(group) == 1 and group[0][0]:
            sub, body = group[0]
            heading = f"{parent} > {sub}"
            packed.append((heading, f"{heading}\n\n{body}"))
            continue
        parts = []
        for sub, body in group:
            parts.append(f"### {sub}\n\n{body}" if sub else body)
        packed.append((parent, f"{parent}\n\n" + "\n\n".join(parts)))
    return packed


def _split_paragraphs(body: str) -> list[str]:
    paragraphs: list[str] = []
    for block in re.split(r"\n\s*\n", body):
        block = block.strip()
        if block:
            paragraphs.append(block)
    return paragraphs


def _split_long_paragraph(paragraph: str, limit: int) -> list[str]:
    lines = paragraph.splitlines()
    if len(paragraph) <= limit:
        return [paragraph]
    if len(lines) > 1:
        # Markdown tables and bullet lists: keep rows/lines intact, batch them.
        pieces: list[str] = []
        current: list[str] = []
        size = 0
        for line in lines:
            if current and size + len(line) + 1 > limit:
                pieces.append("\n".join(current))
                current, size = [], 0
            current.append(line)
            size += len(line) + 1
        if current:
            pieces.append("\n".join(current))
        return pieces
    # A single very long sentence: fall back to sentence boundaries.
    sentences = re.split(r"(?<=[.!?])\s+", paragraph)
    pieces, current = [], ""
    for sentence in sentences:
        if current and len(current) + len(sentence) + 1 > limit:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def _merge_paragraphs(paragraphs: list[str], limit: int) -> list[str]:
    pieces: list[str] = []
    current = ""
    for paragraph in paragraphs:
        for part in _split_long_paragraph(paragraph, limit):
            if current and len(current) + len(part) + 2 > limit:
                pieces.append(current)
                current = part
            else:
                current = f"{current}\n\n{part}".strip()
    if current:
        pieces.append(current)
    return pieces


def chunk_document(path: Path) -> list[Chunk]:
    markdown = path.read_text(encoding="utf-8")
    title, sections = _split_sections(markdown)
    title = title or path.stem

    units: list[tuple[str, str]] = []
    for heading, body in sections:
        blocks = _split_blocks(body)
        units.extend(_pack_section(heading, blocks, MAX_CHUNK_CHARS))

    # Merge a few tiny neighbouring sections into one chunk. This keeps the
    # number of embedding requests comfortably below the free-tier limit while
    # leaving each merged chunk short and self-contained.
    merged: list[tuple[str, str]] = []
    group: list[tuple[str, str]] = []
    size = 0
    for heading, text in units:
        if len(text) > MERGE_SMALL_CHARS:
            if group:
                merged.append(_combine(group))
                group, size = [], 0
            merged.append((heading, text))
            continue
        if group and size + len(text) + 4 > MERGE_SMALL_CHARS:
            merged.append(_combine(group))
            group, size = [], 0
        group.append((heading, text))
        size += len(text) + 4
    if group:
        merged.append(_combine(group))

    return [
        Chunk(document=path.name, title=title, heading=heading, text=text)
        for heading, text in merged
    ]


def _combine(group: list[tuple[str, str]]) -> tuple[str, str]:
    if len(group) == 1:
        return group[0]
    heading = " | ".join(dict.fromkeys(name for name, _ in group))
    text = "\n\n".join(text for _, text in group)
    return heading, text


def load_chunks(documents_dir: Path) -> list[Chunk]:
    paths = sorted(documents_dir.glob("*.md"))
    if not paths:
        raise FileNotFoundError(f"No markdown documents found in {documents_dir}")
    chunks: list[Chunk] = []
    for path in paths:
        chunks.extend(chunk_document(path))
    return chunks
