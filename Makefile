.PHONY: install dev train evaluate visualize test lint docker-up docker-down

install:
	pip install -e .

dev:
	pip install -e ".[dev]"

train:
	python scripts/train.py $(ARGS)

evaluate:
	python scripts/evaluate.py $(ARGS)

visualize:
	python scripts/visualize.py $(ARGS)

test:
	pytest tests/ -v

lint:
	ruff check src/ scripts/ tests/

docker-up:
	docker compose up -d

docker-down:
	docker compose down
