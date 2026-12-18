# Contributing

Thanks for improving Fieldnotes.

## Setup

- Backend: Python 3.11+, `pip install -e ".[dev]"` inside `backend/`.
- Frontend: Node.js 20+, `npm ci` inside `frontend/`.
- Fastest end-to-end check: `docker compose -f docker-compose.demo.yml up --build`,
  then `python scripts/evaluate.py --ingest-samples`.

## Before opening a pull request

```sh
cd backend
ruff check app tests ../scripts/evaluate.py
ruff format --check app tests ../scripts/evaluate.py
pytest --cov=app --cov-report=term-missing

cd ../frontend
npm run typecheck
npm run build
```

CI also validates both Compose files and builds both images.

## Guidelines

- Keep provider and vector-store boundaries intact; new backends should
  implement the existing protocols and ship with tests.
- Retrieval, chunking, prompt, or threshold changes should include evaluation
  results (before/after) in the pull request description.
- Do not commit `.env`, credentials, model weights, or user documents.
- Update the README, architecture/evaluation docs, and `CHANGELOG.md` when
  behaviour or configuration changes.
