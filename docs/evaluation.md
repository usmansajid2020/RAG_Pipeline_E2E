# Evaluation

The runner in `scripts/evaluate.py` exercises the deployed `/api/ask` path
against the fixed question set in `evaluation/questions.jsonl`, covering the
four sample documents plus an abstention case.

## Run

Start either the demo or full stack, then:

```sh
python scripts/evaluate.py --ingest-samples
python scripts/evaluate.py --json --min-source-hit-rate 0.8 --min-answer-match-rate 0.8
```

`--ingest-samples` uploads `samples/` first; duplicate detection makes repeat
runs safe. Without it, upload the samples through the UI first.

## Metrics

- **Expected-source hit rate:** answerable questions with at least one
  expected filename among returned sources.
- **Mean reciprocal rank:** how high the first expected source ranks.
- **Answer keyword match rate:** answers containing an expected phrase
  (case-insensitive). This is a smoke signal, not semantic correctness.
- **Citation validity rate:** grounded answers whose citation numbers all
  refer to returned sources.
- **Abstention accuracy:** unanswerable questions where the system abstains.
- **Latency:** mean, p50, and p95 wall-clock time per question.

The process exits non-zero when source-hit or answer-match rates fall below
the configured thresholds, or citation validity is below 100%.

## Interpretation and limitations

The set is intentionally small, deterministic, and inspectable. It catches
regressions in ingestion, retrieval, citation formatting, and abstention; it
does not prove answer quality, safety, or production performance. Provider,
model, chunking, and threshold changes can all move results, so record the
configuration with any reported numbers.

For a meaningful benchmark, build a representative reviewed dataset; measure
retrieval recall/precision and answer faithfulness/correctness separately;
include adversarial and unanswerable questions; and report latency and cost
alongside quality.
