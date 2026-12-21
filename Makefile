.DEFAULT_GOAL := help
UV ?= uv

.PHONY: help install lint fmt test test-unit test-lua test-integration migrate migrate-sql revision up down seed logs run

help:  ## Show targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-18s %s\n", $$1, $$2}'

install:  ## Create .venv and install all deps (incl. dev)
	$(UV) sync

lint:  ## Ruff + mypy
	$(UV) run ruff check src tests migrations scripts
	$(UV) run ruff format --check src tests migrations scripts
	$(UV) run mypy

fmt:  ## Auto-format
	$(UV) run ruff check --fix src tests migrations scripts
	$(UV) run ruff format src tests migrations scripts

test-unit:  ## Pure unit tests (no Docker, no network)
	$(UV) run pytest -m "not integration"

test-lua:  ## Lua scripts against real Redis (REDIS_URL or testcontainers)
	$(UV) run pytest -m lua

test-integration:  ## All tests needing real services
	$(UV) run pytest -m integration

test:  ## Everything
	$(UV) run pytest

migrate:  ## Apply DB migrations (DATABASE_URL / GW_DATABASE_URL)
	$(UV) run alembic upgrade head

migrate-sql:  ## Render migration SQL without a DB (offline mode)
	$(UV) run alembic upgrade head --sql

revision:  ## New migration: make revision m="message"
	$(UV) run alembic revision -m "$(m)"

run:  ## Run the gateway locally (needs Redis + Postgres; see .env)
	$(UV) run uvicorn gateway.main:app --reload --port 8000

up:  ## Start the stack (gateway, redis, postgres, prometheus, grafana)
	docker compose up -d --build

down:  ## Stop the stack
	docker compose down

seed:  ## Seed pricing + demo team, print an API key (in the compose stack)
	docker compose run --rm gateway python scripts/seed.py

logs:  ## Follow gateway logs
	docker compose logs -f gateway
