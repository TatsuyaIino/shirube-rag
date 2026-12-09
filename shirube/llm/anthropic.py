"""Claude（Anthropic API）。キーは環境変数 ANTHROPIC_API_KEY で渡し、ファイルには書かない。"""

from __future__ import annotations

import os

import httpx

from .base import LLMError

API_URL = "https://api.anthropic.com/v1/messages"


class AnthropicLLM:
    def __init__(self, model: str | None = None, api_key: str | None = None, client: httpx.Client | None = None) -> None:
        self.model = model or os.getenv("SHIRUBE_ANTHROPIC_MODEL", "claude-sonnet-5-5")
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY", "")
        if not self.api_key:
            raise LLMError("ANTHROPIC_API_KEY がありません")
        self.client = client or httpx.Client(timeout=60)
        self.name = f"anthropic:{self.model}"

    def complete(self, system: str, user: str, *, max_tokens: int = 800, temperature: float = 0.0) -> str:
        try:
            r = self.client.post(
                API_URL,
                headers={"x-api-key": self.api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
                json={
                    "model": self.model,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "system": system,
                    "messages": [{"role": "user", "content": user}],
                },
            )
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise LLMError(f"Claude の呼び出しに失敗しました: {e}") from e
        data = r.json()
        return "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
