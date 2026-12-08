from fastapi import HTTPException

from app.core.config import get_settings
from app.llm.base import LLMClient


def get_llm() -> LLMClient:
    s = get_settings()
    key = s.llm_api_key.get_secret_value()
    if not key or not s.llm_model:
        raise HTTPException(503, "LLM is not configured (set LLM_API_KEY and LLM_MODEL in .env)")
    if s.llm_provider == "gemini":
        from app.llm.gemini import GeminiClient

        return GeminiClient(key, s.llm_model)
    raise HTTPException(503, f"Unsupported LLM provider: {s.llm_provider}")