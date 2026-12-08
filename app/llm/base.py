from typing import Protocol


class LLMError(Exception):
    """The LLM call failed (network, quota, empty answer)."""


class LLMClient(Protocol):
    model_name: str

    def complete(self, system: str, user: str) -> str:
        """Return the model's reply as text (we ask for JSON)."""
        ...