"""Application settings, read from environment variables or the .env file."""
from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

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

    embedding_provider: str = "gemini"
    embedding_model: str = "gemini-embedding-001"
    embedding_batch_size: int = 16
    embedding_dimension: int = 768  # Gemini only: size of each vector (128-3072)
    qdrant_url: str = "http://localhost:6333"
    qdrant_path: str = ""  # if set, use Qdrant's built-in local mode in this folder instead of a server
    qdrant_collection: str = "technical_docs"
    retrieval_top_k: int = 5
    retrieval_min_score: float = 0.6  # raise after checking real scores (Module 3.9)

@lru_cache
def get_settings() -> Settings:
    return Settings()
