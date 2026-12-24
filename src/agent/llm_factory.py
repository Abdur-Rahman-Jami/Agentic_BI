"""LLM provider factory supporting 100% local Ollama and optional Gemini API."""

from __future__ import annotations

import urllib.request
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel

from src.config import settings


def get_llm(
    provider: str | None = None,
    model_name: str | None = None,
    temperature: float = 0.0,
) -> BaseChatModel:
    """Instantiate a chat model for either 'ollama' (local) or 'gemini' (cloud)."""
    chosen = (provider or settings.llm_provider).strip().lower()

    if chosen == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=model_name or settings.ollama_model,
            base_url=settings.ollama_base_url,
            temperature=temperature,
            num_predict=1024,
            num_ctx=4096,
            keep_alive="15m",
            stop=["data:image/", "```", '"chart_created"', '"rows_plotted"'],
        )

    if chosen == "gemini":
        api_key = settings.gemini_api_key
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is not set in .env. Get a free key at https://aistudio.google.com "
                "or switch LLM_PROVIDER to 'ollama'."
            )
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model_name or settings.gemini_model,
            google_api_key=api_key,
            temperature=temperature,
        )

    raise ValueError(f"Unsupported LLM_PROVIDER '{chosen}'. Use 'ollama' or 'gemini'.")


def check_provider_status(provider: str | None = None) -> dict[str, Any]:
    """Check whether the selected LLM provider is ready for live inference."""
    chosen = (provider or settings.llm_provider).strip().lower()
    if chosen == "ollama":
        url = f"{settings.ollama_base_url.rstrip('/')}/api/tags"
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return {"ready": True, "provider": "ollama", "detail": f"Ollama reachable ({settings.ollama_model})"}
        except Exception as exc:  # noqa: BLE001
            return {
                "ready": False,
                "provider": "ollama",
                "detail": f"Ollama not reachable at {settings.ollama_base_url}: {exc}",
            }
        return {"ready": False, "provider": "ollama", "detail": "Ollama did not return HTTP 200."}

    if chosen == "gemini":
        if settings.gemini_api_key:
            return {"ready": True, "provider": "gemini", "detail": f"Gemini API key configured ({settings.gemini_model})"}
        return {"ready": False, "provider": "gemini", "detail": "GEMINI_API_KEY is missing in .env"}

    return {"ready": False, "provider": chosen, "detail": f"Unknown provider: {chosen}"}
