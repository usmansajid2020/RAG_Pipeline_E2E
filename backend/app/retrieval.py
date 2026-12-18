from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

_TOKEN = re.compile(r"[a-z0-9][a-z0-9_'-]*", re.IGNORECASE)
_CITATION = re.compile(r"\[(\d+)\]")
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "do",
    "does",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "the",
    "to",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
}
ABSTENTION_MARKERS = (
    "do not provide enough information",
    "does not provide enough information",
    "not enough information",
    "no documents have been indexed",
    "cannot answer from",
    "can't answer from",
)


def _stem(token: str) -> str:
    """Very small suffix normaliser for lexical matching (not a linguistic stemmer)."""
    if len(token) > 5 and token.endswith("ies"):
        return token[:-3] + "y"
    for suffix in ("ing", "edly", "ed", "es", "s"):
        if len(token) > len(suffix) + 3 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def tokenize(text: str) -> list[str]:
    return [
        _stem(token.lower()) for token in _TOKEN.findall(text) if token.lower() not in STOPWORDS
    ]


@dataclass
class RankedPassage:
    payload: dict
    dense_score: float
    lexical_score: float = 0.0
    fused_score: float = 0.0
    relevance_score: float = 0.0


def _bm25_scores(query: str, documents: list[str]) -> list[float]:
    query_terms = tokenize(query)
    if not query_terms or not documents:
        return [0.0] * len(documents)
    tokenized = [tokenize(document) for document in documents]
    lengths = [max(1, len(tokens)) for tokens in tokenized]
    average_length = sum(lengths) / len(lengths)
    document_frequency = Counter(
        term for tokens in tokenized for term in set(tokens) if term in query_terms
    )
    scores: list[float] = []
    k1, b = 1.5, 0.75
    for tokens, length in zip(tokenized, lengths, strict=True):
        frequencies = Counter(tokens)
        score = 0.0
        for term in query_terms:
            frequency = frequencies.get(term, 0)
            if not frequency:
                continue
            df = document_frequency.get(term, 0)
            idf = math.log(1 + (len(documents) - df + 0.5) / (df + 0.5))
            denominator = frequency + k1 * (1 - b + b * length / average_length)
            score += idf * frequency * (k1 + 1) / denominator
        scores.append(score)
    maximum = max(scores, default=0.0)
    return [score / maximum if maximum else 0.0 for score in scores]


def _jaccard(left: str, right: str) -> float:
    left_set, right_set = set(tokenize(left)), set(tokenize(right))
    if not left_set or not right_set:
        return 0.0
    return len(left_set & right_set) / len(left_set | right_set)


def rank_passages(
    query: str,
    candidates: list[tuple[dict, float]],
    *,
    top_k: int,
    max_per_document: int,
) -> list[RankedPassage]:
    """Fuse dense and lexical ranks, then remove near-duplicate overlap."""
    if not candidates:
        return []
    lexical = _bm25_scores(query, [str(payload.get("text", "")) for payload, _ in candidates])
    passages = [
        RankedPassage(payload=payload, dense_score=float(score), lexical_score=lexical[index])
        for index, (payload, score) in enumerate(candidates)
    ]
    dense_order = sorted(range(len(passages)), key=lambda i: passages[i].dense_score, reverse=True)
    lexical_order = sorted(
        range(len(passages)), key=lambda i: passages[i].lexical_score, reverse=True
    )
    dense_rank = {index: rank for rank, index in enumerate(dense_order, 1)}
    lexical_rank = {index: rank for rank, index in enumerate(lexical_order, 1)}
    for index, passage in enumerate(passages):
        # Reciprocal-rank fusion is scale-free; relevance is a separate,
        # interpretable gate combining clipped cosine and lexical match.
        passage.fused_score = 0.65 / (60 + dense_rank[index]) + 0.35 / (60 + lexical_rank[index])
        passage.relevance_score = (
            0.7 * max(0.0, min(1.0, passage.dense_score)) + 0.3 * passage.lexical_score
        )

    ordered = sorted(passages, key=lambda passage: passage.fused_score, reverse=True)
    selected: list[RankedPassage] = []
    deferred: list[RankedPassage] = []
    per_document: Counter[str] = Counter()
    for passage in ordered:
        duplicate = any(
            passage.payload.get("document_id") == kept.payload.get("document_id")
            and _jaccard(str(passage.payload.get("text", "")), str(kept.payload.get("text", "")))
            >= 0.72
            for kept in selected
        )
        if duplicate:
            continue
        document_id = str(passage.payload.get("document_id", ""))
        if per_document[document_id] >= max_per_document:
            deferred.append(passage)
            continue
        selected.append(passage)
        per_document[document_id] += 1
        if len(selected) >= top_k:
            return selected
    for passage in deferred:
        if len(selected) >= top_k:
            break
        selected.append(passage)
    return selected


def validate_citations(answer: str, source_count: int) -> tuple[str, list[int], bool]:
    """Remove citations that cannot refer to a returned source.

    Returns the cleaned answer, sorted valid citation numbers, and whether
    the answer is grounded (valid citation present, or an explicit
    abstention with no fabricated citation).
    """
    cited = [int(value) for value in _CITATION.findall(answer)]
    valid = sorted({value for value in cited if 1 <= value <= source_count})

    def replace(match: re.Match[str]) -> str:
        return match.group(0) if int(match.group(1)) in valid else ""

    cleaned = re.sub(r"\s+([.,;:!?])", r"\1", _CITATION.sub(replace, answer)).strip()
    lowered = cleaned.lower()
    abstained = any(marker in lowered for marker in ABSTENTION_MARKERS)
    grounded = bool(valid) or abstained
    return cleaned, valid, grounded
