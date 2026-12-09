"""大規模言語モデル（LLM）の呼び出し口。提供元ごとの違いはここに閉じ込める。"""

from .base import LLM, LLMError, extract_json
from .fake import ScriptedLLM

__all__ = ["LLM", "LLMError", "ScriptedLLM", "extract_json", "make_llm"]


def make_llm(provider: str | None):
    """環境変数で選ぶ。キーがなければ None（LLMなしで動く部品に切り替える）。"""
    import os

    provider = (provider or os.getenv("SHIRUBE_LLM", "")).lower()
    if provider in ("", "none"):
        if os.getenv("ANTHROPIC_API_KEY"):
            provider = "anthropic"
        elif os.getenv("AZURE_OPENAI_API_KEY"):
            provider = "azure"
        else:
            return None
    if provider == "anthropic":
        from .anthropic import AnthropicLLM

        return AnthropicLLM()
    if provider == "azure":
        from .azure_openai import AzureOpenAILLM

        return AzureOpenAILLM()
    raise ValueError(f"未対応のLLMの提供元です: {provider}")
