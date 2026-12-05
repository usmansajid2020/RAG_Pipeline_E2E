# Evaluation

The evaluation runner in `scripts/evaluate.py` exercises the deployed `/api/ask` path against a small fixed question set in `evaluation/questions.jsonl`.

## Run

1. Start the stack and pull the configured models (see the root README).
2. Upload `samples/employee-handbook.txt` and `samples/security-baseline.md` through the UI.
3. From the project root, run:

   ```sh
   python scripts/evaluate.py --base-url http://localhost:8000
   ```

The runner reports:

- **Expected-source hit rate:** fraction of questions where at least one returned source matches an expected filename.
- **Answer keyword match rate:** fraction of answers containing at least one expected phrase (case-insensitive).

## Interpretation and limitations

The set is intentionally small, deterministic, and inspectable. It is an end-to-end smoke evaluation, not proof of answer quality, safety, or production performance. Model output, chunk boundaries, embedding model, and provider can affect results. Retrieval scores are not confidence probabilities. For a meaningful benchmark, build a representative, reviewed dataset; measure retrieval recall/precision and answer faithfulness/correctness separately; report provider/model/version and configuration; and evaluate abstention, latency, and cost.
