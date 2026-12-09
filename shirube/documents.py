"""文書の読み込み（Markdown・テキスト・PDF）。"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

_FRONT_MATTER = re.compile(r"^---\n(.*?)\n---\n", re.S)


@dataclass
class Document:
    doc_id: str
    title: str
    text: str  # Markdown本文（フロントマターは除く）
    source: str = ""
    meta: dict[str, str] = field(default_factory=dict)

    @property
    def contact(self) -> str:
        return self.meta.get("contact", "")


def doc_id_from_path(path: Path) -> str:
    """'03_travel.md' → 'travel'（先頭の番号を外す）。"""
    stem = path.stem
    return re.sub(r"^\d+[_-]", "", stem) or stem


def parse_markdown(text: str, doc_id: str, source: str = "") -> Document:
    meta: dict[str, str] = {}
    m = _FRONT_MATTER.match(text)
    if m:
        for line in m.group(1).splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip()
        text = text[m.end():]
    title = meta.get("title", "")
    if not title:
        h1 = re.search(r"^#\s+(.+)$", text, re.M)
        title = h1.group(1).strip() if h1 else doc_id
    return Document(doc_id=doc_id, title=title, text=text.strip() + "\n", source=source, meta=meta)


def load_file(path: Path) -> Document:
    path = Path(path)
    doc_id = doc_id_from_path(path)
    suffix = path.suffix.lower()
    if suffix in {".md", ".markdown"}:
        return parse_markdown(path.read_text(encoding="utf-8"), doc_id, str(path))
    if suffix == ".txt":
        body = path.read_text(encoding="utf-8")
        return Document(doc_id=doc_id, title=path.stem, text=body, source=str(path))
    if suffix == ".pdf":
        return _load_pdf(path, doc_id)
    raise ValueError(f"対応していない形式です: {path.name}（.md / .txt / .pdf）")


def _load_pdf(path: Path, doc_id: str) -> Document:
    try:
        from pypdf import PdfReader
    except ImportError as e:  # pragma: no cover - 依存がないとき
        raise RuntimeError("PDFを読むには pypdf が必要です（pip install pypdf）") from e
    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages, 1):
        # ページを見出しとして残し、引用でページ番号を示せるようにする
        pages.append(f"## {i}ページ\n\n{(page.extract_text() or '').strip()}\n")
    return Document(doc_id=doc_id, title=path.stem, text="\n".join(pages), source=str(path))


def load_directory(directory: Path) -> list[Document]:
    docs = [load_file(p) for p in sorted(Path(directory).iterdir()) if p.suffix.lower() in {".md", ".markdown", ".txt", ".pdf"}]
    if not docs:
        raise ValueError(f"文書が見つかりません: {directory}")
    return docs
