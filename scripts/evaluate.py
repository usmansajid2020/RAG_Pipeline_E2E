#!/usr/bin/env python3
"""Run the fixed RAG smoke evaluation against a running API.

Examples:
    python scripts/evaluate.py --ingest-samples
    python scripts/evaluate.py --json --min-source-hit-rate 0.8
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import time
import uuid
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.evaluation import EvaluationReport, evaluate_case  # noqa: E402


def request_json(url: str, payload: dict, timeout: float) -> dict:
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def upload_sample(base_url: str, path: Path, timeout: float) -> dict:
    boundary = f"----fieldnotes-{uuid.uuid4().hex}"
    content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    body = b"".join(
        [
            f"--{boundary}\r\n".encode(),
            (
                f'Content-Disposition: form-data; name="file"; filename="{path.name}"\r\n'
                f"Content-Type: {content_type}\r\n\r\n"
            ).encode(),
            path.read_bytes(),
            f"\r\n--{boundary}--\r\n".encode(),
        ]
    )
    request = Request(
        f"{base_url}/api/documents",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--questions", type=Path, default=ROOT / "evaluation" / "questions.jsonl")
    parser.add_argument(
        "--ingest-samples",
        action="store_true",
        help="Upload every file in samples/ first (duplicates are detected).",
    )
    parser.add_argument("--samples-dir", type=Path, default=ROOT / "samples")
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--json", action="store_true", help="Print a JSON report.")
    parser.add_argument("--min-source-hit-rate", type=float, default=1.0)
    parser.add_argument("--min-answer-match-rate", type=float, default=1.0)
    args = parser.parse_args()
    base_url = args.base_url.rstrip("/")

    try:
        if args.ingest_samples:
            for sample in sorted(args.samples_dir.iterdir()):
                if sample.is_file():
                    result = upload_sample(base_url, sample, args.timeout)
                    state = "duplicate" if result.get("duplicate") else "indexed"
                    print(f"{state}: {sample.name} ({result.get('chunks')} chunks)")
        cases = [
            json.loads(line)
            for line in args.questions.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not cases:
            print("Evaluation dataset is empty.", file=sys.stderr)
            return 2
        report = EvaluationReport()
        for case in cases:
            started = time.perf_counter()
            result = request_json(
                f"{base_url}/api/ask", {"question": case["question"]}, args.timeout
            )
            latency_ms = (time.perf_counter() - started) * 1000
            report.cases.append(evaluate_case(case, result, latency_ms))
    except (HTTPError, URLError, TimeoutError, OSError, ValueError) as error:
        print(f"Evaluation failed: {error}", file=sys.stderr)
        return 2

    summary = report.summary()
    if args.json:
        print(
            json.dumps(
                {
                    "summary": summary,
                    "cases": [case.__dict__ for case in report.cases],
                },
                indent=2,
            )
        )
    else:
        for case in report.cases:
            passed = (
                case.answer_match
                and case.citations_valid
                and (case.source_hit or case.abstention_correct)
            )
            print(
                f"{'PASS' if passed else 'FAIL'} source="
                f"{'hit' if case.source_hit else 'miss'} "
                f"answer={'match' if case.answer_match else 'miss'} "
                f"citations={'valid' if case.citations_valid else 'invalid'} "
                f"{case.latency_ms:.0f}ms: {case.question}"
            )
        print(f"Expected-source hit rate: {summary['expected_source_hit_rate']:.0%}")
        print(f"Mean reciprocal rank: {summary['mean_reciprocal_rank']:.3f}")
        print(f"Answer keyword match rate: {summary['answer_keyword_match_rate']:.0%}")
        print(f"Citation validity rate: {summary['citation_validity_rate']:.0%}")
        if summary["abstention_accuracy"] is not None:
            print(f"Abstention accuracy: {summary['abstention_accuracy']:.0%}")
        print(
            "Latency ms: "
            f"mean={summary['latency_ms']['mean']:.0f} "
            f"p50={summary['latency_ms']['p50']:.0f} "
            f"p95={summary['latency_ms']['p95']:.0f}"
        )
    passed = (
        summary["expected_source_hit_rate"] >= args.min_source_hit_rate
        and summary["answer_keyword_match_rate"] >= args.min_answer_match_rate
        and summary["citation_validity_rate"] == 1.0
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
