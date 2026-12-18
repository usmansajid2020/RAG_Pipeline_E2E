from __future__ import annotations

import statistics
from dataclasses import dataclass, field


@dataclass
class CaseResult:
    question: str
    expected_filenames: list[str]
    returned_filenames: list[str]
    source_hit: bool
    reciprocal_rank: float
    answer_match: bool
    citations_valid: bool
    abstention_correct: bool | None
    latency_ms: float


@dataclass
class EvaluationReport:
    cases: list[CaseResult] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.cases)

    def _rate(self, values: list[bool]) -> float:
        return sum(values) / len(values) if values else 0.0

    def summary(self) -> dict:
        answerable = [case for case in self.cases if case.expected_filenames]
        abstention = [case for case in self.cases if case.abstention_correct is not None]
        latencies = sorted(case.latency_ms for case in self.cases)
        p95 = latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))] if latencies else 0.0
        return {
            "cases": self.total,
            "expected_source_hit_rate": round(
                self._rate([case.source_hit for case in answerable]), 4
            ),
            "mean_reciprocal_rank": round(
                statistics.fmean([case.reciprocal_rank for case in answerable])
                if answerable
                else 0.0,
                4,
            ),
            "answer_keyword_match_rate": round(
                self._rate([case.answer_match for case in self.cases]), 4
            ),
            "citation_validity_rate": round(
                self._rate([case.citations_valid for case in self.cases]), 4
            ),
            "abstention_accuracy": round(
                self._rate([bool(case.abstention_correct) for case in abstention]), 4
            )
            if abstention
            else None,
            "latency_ms": {
                "mean": round(statistics.fmean(latencies), 2) if latencies else 0.0,
                "p50": round(statistics.median(latencies), 2) if latencies else 0.0,
                "p95": round(p95, 2),
            },
        }


def evaluate_case(case: dict, result: dict, latency_ms: float) -> CaseResult:
    expected = list(case.get("expected_filenames", []))
    sources = result.get("sources", [])
    returned = [str(source.get("filename", "")) for source in sources]
    rank = next(
        (index for index, name in enumerate(returned, 1) if name in expected),
        None,
    )
    answer = str(result.get("answer", "")).casefold()
    phrases = [str(phrase).casefold() for phrase in case.get("expected_answer_phrases", [])]
    answer_match = any(phrase in answer for phrase in phrases) if phrases else True
    citations = result.get("citations", [])
    citations_valid = bool(result.get("grounded")) and all(
        isinstance(value, int) and 1 <= value <= len(sources) for value in citations
    )
    expect_abstention = bool(case.get("expect_abstention", False))
    abstention_correct = None
    if expect_abstention or not expected:
        abstention_correct = bool(result.get("retrieval", {}).get("abstained")) or not citations
    return CaseResult(
        question=str(case["question"]),
        expected_filenames=expected,
        returned_filenames=returned,
        source_hit=rank is not None,
        reciprocal_rank=1.0 / rank if rank else 0.0,
        answer_match=answer_match,
        citations_valid=citations_valid,
        abstention_correct=abstention_correct,
        latency_ms=latency_ms,
    )
