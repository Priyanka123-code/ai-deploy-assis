"""Quick check: is the Gemini model answering, and how fast?
Run from the project folder:   python try_llm.py            (model from .env)
                               python try_llm.py gemini-3.8-flash
Uses one request of the daily quota. Never prints the key."""
import sys
import time

from app.core.config import get_settings
from app.llm.base import LLMError
from app.llm.gemini import GeminiClient

settings = get_settings()
model = sys.argv[1] if len(sys.argv) > 1 else settings.llm_model
client = GeminiClient(settings.llm_api_key.get_secret_value(), model, max_retries=0, timeout_seconds=30)
start = time.time()
try:
    reply = client.complete("Reply with JSON only.", 'Return {"ok": true}')
    print(f"{model}: OK in {time.time() - start:.1f}s -> {reply.strip()[:80]}")
except LLMError as exc:
    print(f"{model}: FAILED after {time.time() - start:.1f}s -> {exc}")