from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    gemini_api_key: SecretStr = SecretStr("")
    llm_model: str = "gemini-3.5-flash-lite"
    # Backup when the first model fails: Groq if its key is set, else another Gemini model.
    groq_api_key: SecretStr = SecretStr("")
    groq_model: str = "openai/gpt-oss-120b"
    llm_fallback_model: str = "gemini-3.8-flash"
    embedding_model: str = "gemini-embedding-2"
    embedding_dimensions: int = 768
    llm_timeout_seconds: float = 15
    llm_start_seconds: float = 6  # How long the first model may take to start answering.
    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_api_key: SecretStr = SecretStr("")  # Only needed for Qdrant Cloud.
    collection: str = "kubernetes_docs"
    min_similarity: float = 0.60
    context_chunks: int = 6

    urls_file: Path = ROOT / "urls.txt"
    data_dir: Path = ROOT / "data"
    request_delay_seconds: float = 1.5
    user_agent: str = "k8s-docs-qa/0.1"


settings = Settings()
