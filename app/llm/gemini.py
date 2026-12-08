from google import genai
from google.genai import types

from app.llm.base import LLMError


class GeminiClient:
    def __init__(self, api_key: str, model: str):
        self.model_name = model
        self._client = genai.Client(api_key=api_key)

    def complete(self, system: str, user: str) -> str:
        try:
            resp = self._client.models.generate_content(
                model=self.model_name,
                contents=user,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    response_mime_type="application/json",
                    temperature=0,
                ),
            )
        except Exception as exc:  # SDK raises many types; keep only the class name
            raise LLMError(type(exc).__name__) from exc
        if not resp.text:
            raise LLMError("empty response")
        return resp.text