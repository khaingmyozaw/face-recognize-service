.PHONY: help install install-dev run dev test lint format clean docker-build docker-up docker-down download-models

PYTHON ?= python3.12
VENV ?= .venv
PIP := $(VENV)/bin/pip
PY := $(VENV)/bin/python

help:
	@echo "Face Recognition Service - available targets:"
	@echo "  install         Install runtime dependencies into $(VENV)"
	@echo "  install-dev     Install runtime + dev dependencies into $(VENV)"
	@echo "  download-models Pre-fetch InsightFace model into ./models"
	@echo "  run             Run production-style server (workers from .env)"
	@echo "  dev             Run development server with --reload"
	@echo "  test            Run pytest suite"
	@echo "  lint            Run ruff check"
	@echo "  format          Run ruff format"
	@echo "  docker-build    Build Docker image"
	@echo "  docker-up       Start service via docker-compose"
	@echo "  docker-down     Stop docker-compose stack"
	@echo "  clean           Remove caches and virtual env"

$(VENV):
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip

install: $(VENV)
	$(PIP) install -r requirements.txt
	-$(PIP) uninstall -y opencv-python opencv-contrib-python
	$(PIP) install --force-reinstall --no-deps "opencv-python-headless>=4.11.0,<5"

install-dev: $(VENV)
	$(PIP) install -r requirements-dev.txt
	-$(PIP) uninstall -y opencv-python opencv-contrib-python
	$(PIP) install --force-reinstall --no-deps "opencv-python-headless>=4.11.0,<5"

download-models: $(VENV)
	$(PY) scripts/download_models.py

run: $(VENV)
	$(VENV)/bin/uvicorn app.main:app --host 0.0.0.0 --port 8088

dev: $(VENV)
	$(VENV)/bin/uvicorn app.main:app --host 0.0.0.0 --port 8088 --reload

test: $(VENV)
	$(VENV)/bin/pytest

lint: $(VENV)
	$(VENV)/bin/ruff check app tests scripts

format: $(VENV)
	$(VENV)/bin/ruff format app tests scripts

docker-build:
	docker build -t face-rec-service:latest .

docker-up:
	docker compose up -d

docker-down:
	docker compose down

clean:
	rm -rf $(VENV) .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
