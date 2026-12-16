import logging
import time
from typing import Callable

from google import genai
from google.genai import types

from app.llm.base import LLMError

logger = logging.getLogger(__name__)

RETRY_CODES = {429, 500, 502, 503, 504}  # rate limit or Google-side trouble: worth one more try


class GeminiClient:
    def __init__(
        self,
        api_key: str,
        model: str,
        max_retries: int = 2,
        client=None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.model_name = model
        self._client = client or genai.Client(api_key=api_key)
        self._max_retries = max_retries
        self._sleep = sleep

    def complete(self, system: str, user: str) -> str:
        config = types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            temperature=0,
        )
        for attempt in range(self._max_retries + 1):
            try:
                resp = self._client.models.generate_content(model=self.model_name, contents=user, config=config)
                break
            except Exception as exc:  # SDK raises many types; keep only the class name and HTTP code
                code = getattr(exc, "code", None)
                if code in RETRY_CODES and attempt < self._max_retries:
                    delay = float(min(2 ** (attempt + 1), 10))
                    logger.warning("Gemini returned HTTP %s; retrying in %.0fs", code, delay)
                    self._sleep(delay)
                    continue
                name = type(exc).__name__
                raise LLMError(f"{name} (HTTP {code})" if code else name) from exc
        if not resp.text:
            raise LLMError("empty response")
        return resp.text