"""根拠の検証（グラウンディングの確認）。

LLMの回答をそのまま信じず、プログラムで次を確かめる。
- 引用がない文、検索結果にない抜粋を指す引用がないか
- 回答の数字（12,000円・5営業日など）が、引用した抜粋に本当に書かれているか
- 回答の文が、引用した抜粋とどれだけ重なっているか（文字bi-gramの再現率）

問題があれば「要確認」として画面に出し、人が確かめられるようにする。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .chunking import Chunk
from .generation import Answer
from .textutil import char_bigrams, numbers_with_units

LOW_SUPPORT = 0.35


@dataclass
class SentenceCheck:
    text: str
    chunk_ids: list[str]
    support: float
    issues: list[str] = field(default_factory=list)


@dataclass
class GroundingReport:
    sentences: list[SentenceCheck]

    @property
    def ok(self) -> bool:
        return all(not s.issues for s in self.sentences)

    @property
    def issues(self) -> list[str]:
        return [f"{i + 1}文目: {msg}" for i, s in enumerate(self.sentences) for msg in s.issues]

    @property
    def mean_support(self) -> float:
        return sum(s.support for s in self.sentences) / len(self.sentences) if self.sentences else 0.0


def verify(answer: Answer, retrieved: list[Chunk]) -> GroundingReport:
    by_id = {c.chunk_id: c for c in retrieved}
    checks: list[SentenceCheck] = []
    for s in answer.sentences:
        issues: list[str] = []
        known = [cid for cid in s.chunk_ids if cid in by_id]
        unknown = [cid for cid in s.chunk_ids if cid not in by_id]
        if not s.chunk_ids:
            issues.append("引用がありません")
        if unknown:
            issues.append(f"検索結果にない引用: {', '.join(unknown)}")
        source_text = "\n".join(by_id[c].index_text() for c in known)
        missing_numbers = sorted(numbers_with_units(s.text) - numbers_with_units(source_text)) if known else []
        if missing_numbers:
            issues.append(f"引用元にない数字: {', '.join(missing_numbers)}")
        sent_bi = char_bigrams(s.text)
        support = len(sent_bi & char_bigrams(source_text)) / len(sent_bi) if sent_bi and known else 0.0
        if known and support < LOW_SUPPORT:
            issues.append(f"引用元との重なりが少ない（{support:.0%}）")
        checks.append(SentenceCheck(s.text, s.chunk_ids, round(support, 3), issues))
    return GroundingReport(checks)
