.PHONY: demo up down test lint evaluate

demo:
	docker compose -f docker-compose.demo.yml up --build

up:
	docker compose up --build -d

down:
	docker compose down
	docker compose -f docker-compose.demo.yml down

test:
	cd backend && python -m pytest --cov=app --cov-report=term-missing
	cd frontend && npm run typecheck && npm run build

lint:
	cd backend && ruff check app tests ../scripts/evaluate.py && ruff format --check app tests ../scripts/evaluate.py

evaluate:
	python scripts/evaluate.py --ingest-samples
