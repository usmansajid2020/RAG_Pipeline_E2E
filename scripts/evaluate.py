import argparse
import json
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the small RAG answer and source smoke evaluation."
    )
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument(
        "--questions",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "evaluation" / "questions.jsonl",
    )
    args = parser.parse_args()
    cases = [
        json.loads(line)
        for line in args.questions.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    source_hits = 0
    answer_matches = 0

    for case in cases:
        body = json.dumps({"question": case["question"]}).encode("utf-8")
        request = Request(
            f"{args.base_url.rstrip('/')}/api/ask",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=180) as response:
                result = json.loads(response.read())
        except (HTTPError, URLError, TimeoutError) as error:
            print(f"Evaluation request failed: {error}", file=sys.stderr)
            return 2

        filenames = {source["filename"] for source in result.get("sources", [])}
        answer = result.get("answer", "").casefold()
        source_hit = any(name in filenames for name in case["expected_filenames"])
        answer_match = any(
            phrase.casefold() in answer for phrase in case["expected_answer_phrases"]
        )
        source_hits += source_hit
        answer_matches += answer_match
        print(
            f"{'PASS' if source_hit and answer_match else 'FAIL'} "
            f"source={'hit' if source_hit else 'miss'} "
            f"answer={'match' if answer_match else 'miss'}: {case['question']}"
        )

    total = len(cases)
    if not total:
        print("Evaluation dataset is empty.", file=sys.stderr)
        return 2
    print(f"Expected-source hit rate: {source_hits}/{total} ({source_hits / total:.0%})")
    print(f"Answer keyword match rate: {answer_matches}/{total} ({answer_matches / total:.0%})")
    return 0 if source_hits == total and answer_matches == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
