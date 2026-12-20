from functools import lru_cache
from typing import Literal, Self

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Fieldnotes — End-to-End RAG Pipeline"
    app_version: str = "1.2.0"
    environment: str = "development"
    log_level: str = "INFO"
    log_json: bool = True
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]

    vector_store: Literal["qdrant", "memory"] = "qdrant"
    qdrant_url: str = "http://qdrant:6333"
    qdrant_collection: str = Field(default="knowledge", pattern=r"^[A-Za-z0-9_-]{1,128}$")

    llm_provider: Literal["demo", "ollama", "openai-compatible"] = "ollama"
    llm_base_url: str = "http://ollama:11434/v1"
    llm_api_key: SecretStr = SecretStr("ollama")
    chat_model: str = "qwen2.5:3b"
    embedding_model: str = "nomic-embed-text"
    provider_timeout_seconds: float = Field(default=60.0, gt=0, le=600)
    provider_max_retries: int = Field(default=2, ge=0, le=5)
    embedding_batch_size: int = Field(default=32, ge=1, le=256)

    top_k: int = Field(default=5, ge=1, le=20)
    retrieval_candidate_multiplier: int = Field(default=4, ge=1, le=20)
    retrieval_min_score: float = Field(default=0.12, ge=0.0, le=1.0)
    max_sources_per_document: int = Field(default=2, ge=1, le=20)

    chunk_size: int = Field(default=1000, ge=100, le=8000)
    chunk_overlap: int = Field(default=150, ge=0, le=2000)
    max_upload_bytes: int = Field(default=20 * 1024 * 1024, ge=1024)
    max_extracted_chars: int = Field(default=2_000_000, ge=1000)
    max_document_chunks: int = Field(default=2000, ge=1)
    max_pdf_pages: int = Field(default=500, ge=1)
    max_docx_uncompressed_bytes: int = Field(default=50 * 1024 * 1024, ge=1024)

    @field_validator("llm_base_url", "qdrant_url")
    @classmethod
    def urls_must_be_http(cls, value: str) -> str:
        value = value.rstrip("/")
        if not value.startswith(("http://", "https://")):
            raise ValueError("Service URLs must start with http:// or https://.")
        return value

    @model_validator(mode="after")
    def validate_relationships(self) -> Self:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")
        if self.llm_provider == "openai-compatible" and not self.llm_api_key.get_secret_value():
            raise ValueError("LLM_API_KEY is required for the openai-compatible provider.")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
