import logging
import time
from typing import Callable

from google import genai
from google.genai import types

from app.llm.base import LLMError

logger = logging.getLogger(__name__)

RETRY_CODES = {429, 500, 502, 503, 504}  # rate limit or Google-side trouble: worth one more try


def _is_retryable(exc: Exception, code) -> bool:
    return code in RETRY_CODES or "Timeout" in type(exc).__name__  # a request that took too long: try again


class GeminiClient:
    def __init__(
        self,
        api_key: str,
        model: str,
        max_retries: int = 1,
        timeout_seconds: float = 120.0,
        client=None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.model_name = model
        # a slow answer is cheaper than a timed-out one: every failed attempt still counts against the daily quota
        self._client = client or genai.Client(
            api_key=api_key, http_options=types.HttpOptions(timeout=int(timeout_seconds * 1000))
        )
        self.max_retries = max_retries  # public: callers that must save quota can lower it
        self._sleep = sleep

    def complete(self, system: str, user: str) -> str:
        config = types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            temperature=0,
        )
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._client.models.generate_content(model=self.model_name, contents=user, config=config)
                break
            except Exception as exc:  # SDK raises many types; keep only the class name and HTTP code
                code = getattr(exc, "code", None)
                if _is_retryable(exc, code) and attempt < self.max_retries:
                    delay = float(min(2 ** (attempt + 1), 10))
                    logger.warning("Gemini call failed (%s); retrying in %.0fs", code or type(exc).__name__, delay)
                    self._sleep(delay)
                    continue
                name = type(exc).__name__
                raise LLMError(f"{name} (HTTP {code})" if code else name) from exc
        if not resp.text:
            raise LLMError("empty response")
        return resp.text