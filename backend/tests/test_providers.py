import pytest
from pydantic import ValidationError

from app.config import Settings
from app.providers import LLMProvider


def test_provider_rejects_unknown_provider():
    with pytest.raises(ValueError, match="llm_provider"):
        LLMProvider(Settings(llm_provider="other"))


def test_hosted_provider_requires_api_key():
    with pytest.raises(ValueError, match="LLM_API_KEY"):
        LLMProvider(Settings(llm_provider="openai-compatible", llm_api_key=""))


def test_chunk_overlap_must_be_less_than_chunk_size():
    with pytest.raises(ValidationError, match="CHUNK_OVERLAP must be smaller"):
        Settings(chunk_size=100, chunk_overlap=100)
