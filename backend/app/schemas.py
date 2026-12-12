from pydantic import BaseModel, Field, field_validator


class DocumentSummary(BaseModel):
    id: str
    filename: str
    content_type: str
    chunks: int


class SourceCitation(BaseModel):
    document_id: str
    filename: str
    chunk_index: int
    text: str
    score: float


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=20)

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Question must not be blank.")
        return value


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceCitation]
