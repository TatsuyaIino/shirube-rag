"""構造を保つチャンク分割（structure-aware chunking）。

固定の文字数で切ると、表が途中で切れたり、「第6条（宿泊費）」の見出しと本文が
別々のチャンクになったりする。ここでは Markdown の見出しの木をたどり、

- いちばん下の見出しの節（例: 第6条）を1チャンクにする
- 表とリストの1項目は途中で切らない（長すぎる表は、見出し行をくり返して行で分ける）
- 各チャンクに「文書名 > 章 > 条」のパンくずを持たせる

ことで、検索の単位と引用の単位をそろえる。比較用に固定長の分割（fixed_size_chunks）も置く。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .documents import Document

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_ARTICLE = re.compile(r"第\s*(\d+)\s*条")
_QA = re.compile(r"^Q\s*(\d+)", re.I)
_NUMBERED = re.compile(r"^(\d+)[.．、]")


@dataclass
class Chunk:
    chunk_id: str        # 例: travel:a6 （長い節を分けたときは travel:a6#2）
    section_id: str      # 引用・評価の単位（例: travel:a6）
    doc_id: str
    doc_title: str
    breadcrumb: list[str]  # 文書名の下の見出し（例: ["第3章 旅費", "第6条（宿泊費）"]）
    text: str            # 本文（Markdownのまま。表も含む）
    contact: str = ""
    order: int = 0
    part: int = 1
    meta: dict[str, str] = field(default_factory=dict)

    @property
    def heading(self) -> str:
        return self.breadcrumb[-1] if self.breadcrumb else self.doc_title

    def path(self) -> str:
        """『出張旅費規程』第3章 旅費 > 第6条（宿泊費）"""
        crumbs = " > ".join(self.breadcrumb)
        return f"『{self.doc_title}』" + (f" {crumbs}" if crumbs else "") + ("（続き）" if self.part > 1 else "")

    def index_text(self, context: str | None = None, structure: bool = True) -> str:
        """検索の索引に入れる文字列。structure=False は本文だけ（比較用）。"""
        parts = []
        if context:
            parts.append(context)
        if structure:
            parts.append(self.path())
        parts.append(self.text)
        return "\n".join(parts)

    def sections(self) -> set[str]:
        """このチャンクが含む節のid（固定長チャンクは複数の節にまたがることがある）。"""
        extra = self.meta.get("sections")
        return set(extra.split(",")) if extra else {self.section_id}


@dataclass
class _Block:
    kind: str  # paragraph | list | table
    lines: list[str]

    def render(self) -> str:
        return "\n".join(self.lines)

    def __len__(self) -> int:
        return len(self.render())


@dataclass
class _Section:
    section_id: str
    crumbs: list[str]
    lines: list[str]


def _section_key(heading: str, fallback_index: int) -> str:
    if m := _ARTICLE.search(heading):
        return f"a{int(m.group(1))}"
    if m := _QA.match(heading):
        return f"q{int(m.group(1))}"
    if m := _NUMBERED.match(heading):
        return f"s{int(m.group(1))}"
    return f"h{fallback_index}"


def _walk_sections(doc: Document) -> list[_Section]:
    """見出しごとの節（パンくずと本文の行）を、文書の順に返す。本文のない節は除く。"""
    out: list[_Section] = []
    stack: list[tuple[int, str]] = []
    body: list[str] = []
    used: set[str] = set()

    def flush() -> None:
        if not any(line.strip() for line in body):
            return
        crumbs = [h for lvl, h in stack if lvl > 1]
        key = _section_key(crumbs[-1], len(out) + 1) if crumbs else "intro"
        while key in used:  # 同じ番号の見出しが2つあるとき
            key += "x"
        used.add(key)
        out.append(_Section(f"{doc.doc_id}:{key}", crumbs, list(body)))

    for line in doc.text.splitlines():
        m = _HEADING.match(line)
        if not m:
            body.append(line)
            continue
        flush()
        body = []
        level, title = len(m.group(1)), m.group(2).strip()
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
    flush()
    return out


def _parse_blocks(lines: list[str]) -> list[_Block]:
    """段落・リスト・表のまとまりに分ける（空行で区切る。表とリストは連続する行をまとめる）。"""
    blocks: list[_Block] = []
    cur: _Block | None = None
    for raw in lines:
        line = raw.rstrip()
        if not line.strip():
            cur = None
            continue
        stripped = line.lstrip()
        if stripped.startswith("|"):
            kind = "table"
        elif re.match(r"^([-*+]|\d+[.)])\s+", stripped) or (cur and cur.kind == "list" and line.startswith(("  ", "\t"))):
            kind = "list"
        else:
            kind = "paragraph"
        if cur and cur.kind == kind and kind in {"table", "list"}:
            cur.lines.append(line)
        else:
            cur = _Block(kind, [line])
            blocks.append(cur)
    return blocks


def _split_table(block: _Block, max_chars: int) -> list[_Block]:
    """長い表は、見出し行と区切り行をくり返して行単位で分ける。"""
    if len(block) <= max_chars or len(block.lines) <= 3:
        return [block]
    header, rows = block.lines[:2], block.lines[2:]
    out, cur = [], list(header)
    for row in rows:
        if len("\n".join(cur + [row])) > max_chars and len(cur) > 2:
            out.append(_Block("table", cur))
            cur = list(header)
        cur.append(row)
    out.append(_Block("table", cur))
    return out


def _pack(blocks: list[_Block], max_chars: int) -> list[list[_Block]]:
    """ブロックを途中で切らずに max_chars 以内に詰める（1ブロックが大きいときはそれだけで1つ）。"""
    expanded: list[_Block] = []
    for b in blocks:
        expanded.extend(_split_table(b, max_chars) if b.kind == "table" else [b])
    groups: list[list[_Block]] = []
    cur: list[_Block] = []
    size = 0
    for b in expanded:
        if cur and size + len(b) + 1 > max_chars:
            groups.append(cur)
            cur, size = [], 0
        cur.append(b)
        size += len(b) + 1
    if cur:
        groups.append(cur)
    return groups


def structure_chunks(doc: Document, max_chars: int = 700) -> list[Chunk]:
    """見出しの木にそって分ける（推奨）。"""
    chunks: list[Chunk] = []
    for sec in _walk_sections(doc):
        groups = _pack(_parse_blocks(sec.lines), max_chars)
        for i, group in enumerate(groups, 1):
            chunks.append(
                Chunk(
                    chunk_id=sec.section_id if len(groups) == 1 else f"{sec.section_id}#{i}",
                    section_id=sec.section_id,
                    doc_id=doc.doc_id,
                    doc_title=doc.title,
                    breadcrumb=sec.crumbs,
                    text="\n\n".join(b.render() for b in group),
                    contact=doc.contact,
                    order=len(chunks),
                    part=i,
                )
            )
    return chunks


def fixed_size_chunks(doc: Document, size: int = 300, overlap: int = 60) -> list[Chunk]:
    """比較用：見出しを捨て、本文を決まった文字数で切る（よくある素朴な分け方）。

    評価で正解の節に当たったかを判定できるよう、各チャンクが重なる節のidを meta に残す。
    """
    text_parts: list[str] = []
    owners: list[str] = []  # 文字ごとの節id
    for sec in _walk_sections(doc):
        body = "\n".join(line for line in sec.lines if line.strip()) + "\n"
        text_parts.append(body)
        owners.extend([sec.section_id] * len(body))
    text = "".join(text_parts)
    chunks: list[Chunk] = []
    step = max(1, size - overlap)
    starts = range(0, max(1, len(text) - overlap), step)
    for n, start in enumerate(starts, 1):
        piece = text[start : start + size].strip()
        if not piece:
            continue
        covered = list(dict.fromkeys(owners[start : start + size]))
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}:f{n}",
                section_id=covered[0],
                doc_id=doc.doc_id,
                doc_title=doc.title,
                breadcrumb=[],
                text=piece,
                contact=doc.contact,
                order=n,
                meta={"sections": ",".join(covered)},
            )
        )
    return chunks


def chunk_documents(docs: list[Document], strategy: str = "structure", **kw) -> list[Chunk]:
    out: list[Chunk] = []
    for d in docs:
        out.extend(structure_chunks(d, **kw) if strategy == "structure" else fixed_size_chunks(d, **kw))
    for i, c in enumerate(out):
        c.order = i
    return out
