"""日本語テキストの正規化と分かち書き（辞書なし）。

BM25の語は「英数字はひとまとまり、日本語は2文字ずつ（文字bi-gram）」にする。
形態素解析の辞書が要らず、ブラウザ版（demo/engine.js）でも同じ結果を再現できる。
"""

from __future__ import annotations

import re
import unicodedata

# 英数字（記号の - . を含む語）と、それ以外の文字の並び
_ASCII_WORD = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")
_SPLIT = re.compile(r"[\s、。，．,・「」『』（）()【】\[\]{}<>＜＞!！?？:：;；/／\\\"'`~〜…|＝=＊*#＃—―_]+")
_KANJI_NUM = {"万": 10_000, "千": 1_000}
_NUM_WITH_COMMA = re.compile(r"(?<=\d),(?=\d{3})")


def normalize(text: str) -> str:
    """NFKC（全角英数→半角など）と小文字化。数字の桁区切りのカンマは外す。"""
    t = unicodedata.normalize("NFKC", text).lower()
    return _NUM_WITH_COMMA.sub("", t)


def tokenize(text: str) -> list[str]:
    """BM25用の語に分ける。"""
    tokens: list[str] = []
    for seg in _SPLIT.split(normalize(text)):
        if not seg:
            continue
        pos = 0
        for m in _ASCII_WORD.finditer(seg):
            tokens.extend(_cjk_bigrams(seg[pos : m.start()]))
            word = m.group(0)
            tokens.append(word)
            if "-" in word or "." in word:  # E-809 → e-809, e, 809（どちらの書き方でも当たるように）
                tokens.extend(p for p in re.split(r"[-.]", word) if p)
            pos = m.end()
        tokens.extend(_cjk_bigrams(seg[pos:]))
    return tokens


def _cjk_bigrams(text: str) -> list[str]:
    out: list[str] = []
    for run in text.split("-"):
        run = run.strip()
        if len(run) == 1:
            out.append(run)
        elif run:
            out.extend(run[i : i + 2] for i in range(len(run) - 1))
    return out


def char_bigrams(text: str) -> set[str]:
    """文の重なりを測るための文字bi-gramの集合（記号と空白は除く）。"""
    t = "".join(_SPLIT.split(normalize(text)))
    return {t[i : i + 2] for i in range(len(t) - 1)} if len(t) > 1 else ({t} if t else set())


_SENT_END = re.compile(r"(?<=[。！？!?])\s*|\n+")


def split_sentences(text: str) -> list[str]:
    """句点と改行で文に分ける。表の行やリストの行も1文として扱う。"""
    return [s.strip() for s in _SENT_END.split(text) if s and s.strip()]


_NUMBER = re.compile(r"(\d+(?:\.\d+)?)\s*(万|千)?\s*(円|日|時間|分|年|か月|ヶ月|カ月|週|件|人|回|km|文字|%|営業日)?")


def numbers_with_units(text: str) -> set[str]:
    """文中の「数＋単位」を正規化して取り出す（例: 1万円→10000円、12,000円→12000円）。

    回答の数字が根拠の本文にあるかを確かめるのに使う。
    """
    out: set[str] = set()
    for m in _NUMBER.finditer(normalize(text)):
        num, scale, unit = m.group(1), m.group(2), m.group(3) or ""
        value = float(num) * (_KANJI_NUM[scale] if scale else 1)
        value_s = str(int(value)) if value.is_integer() else str(value)
        unit = {"ヶ月": "か月", "カ月": "か月"}.get(unit, unit)
        out.add(value_s + unit)
    return out
