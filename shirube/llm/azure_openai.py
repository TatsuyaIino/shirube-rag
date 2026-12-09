"""Azure OpenAI Service（Chat Completions）。

社内データを外部に出せない企業では、自社の Azure の中で動くモデルを使うことが多い。
エンドポイント・デプロイ名・キーは環境変数で渡す。
"""

from __future__ import annotations

import os

import httpx

from .base import LLMError


class AzureOpenAILLM:
    def __init__(
        self,
        endpoint: str | None = None,
        deployment: str | None = None,
        api_key: str | None = None,
        api_version: str | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self.endpoint = (endpoint or os.getenv("AZURE_OPENAI_ENDPOINT", "")).rstrip("/")
        self.deployment = deployment or os.getenv("AZURE_OPENAI_DEPLOYMENT", "")
        self.api_key = api_key or os.getenv("AZURE_OPENAI_API_KEY", "")
        self.api_version = api_version or os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21")
        if not (self.endpoint and self.deployment and self.api_key):
            raise LLMError("AZURE_OPENAI_ENDPOINT / AZURE_OPENAI_DEPLOYMENT / AZURE_OPENAI_API_KEY が必要です")
        self.client = client or httpx.Client(timeout=60)
        self.name = f"azure:{self.deployment}"

    def complete(self, system: str, user: str, *, max_tokens: int = 800, temperature: float = 0.0) -> str:
        url = f"{self.endpoint}/openai/deployments/{self.deployment}/chat/completions"
        try:
            r = self.client.post(
                url,
                params={"api-version": self.api_version},
                headers={"api-key": self.api_key},
                json={
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                },
            )
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise LLMError(f"Azure OpenAI の呼び出しに失敗しました: {e}") from e
        choices = r.json().get("choices") or []
        if not choices:
            raise LLMError("Azure OpenAI の返答が空です")
        return choices[0]["message"].get("content") or ""
