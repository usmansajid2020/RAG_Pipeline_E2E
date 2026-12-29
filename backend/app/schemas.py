from pydantic import BaseModel, Field, field_validator


class DocumentSummary(BaseModel):
    id: str
    filename: str
    content_type: str
    chunks: int
    content_hash: str | None = None
    ingested_at: str | None = None
    updated_at: str | None = None
    embedding_model: str | None = None
    duplicate: bool = False


class DocumentChunk(BaseModel):
    chunk_index: int
    text: str
    section: str | None = None
    page_number: int | None = None
    char_start: int | None = None
    char_end: int | None = None


class DocumentChunksResponse(BaseModel):
    document_id: str
    filename: str
    total: int
    limit: int
    offset: int
    chunks: list[DocumentChunk]


class SourceCitation(BaseModel):
    document_id: str
    filename: str
    chunk_index: int
    text: str
    score: float
    dense_score: float | None = None
    lexical_score: float | None = None
    section: str | None = None
    page_number: int | None = None


class RetrievalDiagnostics(BaseModel):
    candidates: int
    returned: int
    abstained: bool
    top_score: float | None = None


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    document_ids: list[str] | None = Field(default=None, max_length=100)
    filenames: list[str] | None = Field(default=None, max_length=100)
    min_score: float | None = Field(default=None, ge=0.0, le=1.0)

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
    grounded: bool
    citations: list[int] = Field(default_factory=list)
    latency_ms: float
    retrieval: RetrievalDiagnostics


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    document_ids: list[str] | None = Field(default=None, max_length=100)
    filenames: list[str] | None = Field(default=None, max_length=100)
    min_score: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("query")
    @classmethod
    def query_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Query must not be blank.")
        return value


class SearchResponse(BaseModel):
    query: str
    sources: list[SourceCitation]
    meets_threshold: bool
    latency_ms: float
    retrieval: RetrievalDiagnostics


class CorpusStats(BaseModel):
    documents: int
    total_chunks: int
    average_chunks_per_document: float
    min_chunks_per_document: int | None = None
    max_chunks_per_document: int | None = None
    documents_by_content_type: dict[str, int] = Field(default_factory=dict)
    chunks_by_content_type: dict[str, int] = Field(default_factory=dict)
    embedding_models: list[str] = Field(default_factory=list)
    oldest_ingested_at: str | None = None
    newest_ingested_at: str | None = None
