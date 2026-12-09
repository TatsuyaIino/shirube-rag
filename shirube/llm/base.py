from __future__ import annotations

import json
import re
from typing import Any, Protocol


class LLMError(RuntimeError):
    """LLMの呼び出しの失敗（通信・形式の誤りなど）。呼び出し側で代わりの処理に切り替える。"""


class LLM(Protocol):
    name: str

    def complete(self, system: str, user: str, *, max_tokens: int = 800, temperature: float = 0.0) -> str: ...


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def extract_json(text: str) -> Any:
    """LLMの返答から JSON を取り出す（```json で囲まれていても、前後に文があってもよい）。"""
    m = _FENCE.search(text)
    candidate = m.group(1) if m else text
    start = min([i for i in (candidate.find("{"), candidate.find("[")) if i >= 0], default=-1)
    if start < 0:
        raise LLMError("返答に JSON がありません")
    end = max(candidate.rfind("}"), candidate.rfind("]"))
    try:
        return json.loads(candidate[start : end + 1])
    except json.JSONDecodeError as e:
        raise LLMError(f"JSON を読めません: {e}") from e
