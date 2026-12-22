"""Quick check: is the Gemini model answering, and how fast?
Run from the project folder:   python try_llm.py                        (model from .env, 30 s limit)
                               python try_llm.py gemini-3.8-flash       (another model)
                               python try_llm.py gemini-3.8-flash 90    (wait up to 90 s)
Uses one request of the daily quota, even when it fails. Never prints the key."""
import sys
import time

from app.core.config import get_settings
from app.llm.base import LLMError
from app.llm.gemini import GeminiClient

settings = get_settings()
model = sys.argv[1] if len(sys.argv) > 1 else settings.llm_model
timeout = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0
client = GeminiClient(settings.llm_api_key.get_secret_value(), model, max_retries=0, timeout_seconds=timeout)
start = time.time()
try:
    reply = client.complete("Reply with JSON only.", 'Return {"ok": true}')
    print(f"{model}: OK in {time.time() - start:.1f}s -> {reply.strip()[:80]}")
except LLMError as exc:
    print(f"{model}: FAILED after {time.time() - start:.1f}s (limit {timeout:.0f}s) -> {exc}")