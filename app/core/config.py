"""Application settings, read from environment variables or the .env file."""
from functools import lru_cache

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", populate_by_name=True)

    app_name: str = "AI Deployment Copilot"
    log_level: str = "INFO"
    storage_dir: str = "storage"
    max_upload_mb: int = 20

    db_host: str = "localhost"
    db_port: int = 5432
    db_name: str = "ai_deploy"
    db_user: str = "ai_deploy_app"
    db_password: SecretStr = SecretStr("")  # SecretStr hides it in logs

    llm_provider: str = "gemini"
    llm_api_key: SecretStr = SecretStr("")
    llm_model: str = ""

    # Embeddings come from Ollama (local or an internal server). Answers come from the LLM_* settings above.
    embedding_provider: str = "ollama"  # "ollama", or "hashing" for offline tests only
    embedding_model: str = "nomic-embed-text"
    embedding_base_url: str = "http://localhost:11434"  # point this at the internal server in production
    embedding_api_key: SecretStr = SecretStr("")  # only if Ollama sits behind a proxy that needs a bearer token
    embedding_timeout: float = 120.0  # seconds per request
    embedding_batch_size: int = 16
    # size of each vector; EMBEDDING_DIMENSIONS is accepted too. nomic-embed-text returns 768.
    embedding_dimension: int = Field(768, validation_alias=AliasChoices("EMBEDDING_DIMENSIONS", "EMBEDDING_DIMENSION"))
    qdrant_url: str = "http://localhost:6333"
    qdrant_path: str = ""  # if set, use Qdrant's built-in local mode in this folder instead of a server
    qdrant_collection: str = "technical_docs_nomic"
    retrieval_top_k: int = 5
    retrieval_neighbors: int = 1  # chunks added before/after each of the best hits so procedures are not cut off (0 = off)
    retrieval_min_score: float = 0.0  # nomic scores differ from Gemini: choose a threshold from real scores after indexing


@lru_cache
def get_settings() -> Settings:
    return Settings()