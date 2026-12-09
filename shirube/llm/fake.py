from __future__ import annotations

from collections.abc import Callable


class ScriptedLLM:
    """テスト用の偽物のLLM。決まった返答を返し、受け取った指示を記録する。"""

    name = "scripted"

    def __init__(self, reply: str | Callable[[str, str], str] | list[str]) -> None:
        self._reply = reply
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str, *, max_tokens: int = 800, temperature: float = 0.0) -> str:
        self.calls.append((system, user))
        if callable(self._reply):
            return self._reply(system, user)
        if isinstance(self._reply, list):
            return self._reply.pop(0)
        return self._reply
