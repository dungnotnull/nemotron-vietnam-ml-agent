.PHONY: help install install-dev uninstall test test-fast test-integration coverage lint format typecheck clean docker docker-gpu docs serve run-example

PYTHON ?= python
PORT ?= 8006

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
	  | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-22s\033[0m %s\n", $$1, $$2}'

install:  ## Install runtime dependencies
	$(PYTHON) -m pip install -e .

install-dev:  ## Install runtime + dev dependencies and pre-commit hooks
	$(PYTHON) -m pip install -e ".[dev]"
	pre-commit install

uninstall:  ## Uninstall the package
	$(PYTHON) -m pip uninstall -y nemotron-vietnam-ml

test:  ## Run full pytest suite (offline)
	$(PYTHON) -m pytest tests/ -v

test-fast:  ## Run tests excluding slow and integration markers
	$(PYTHON) -m pytest tests/ -v -m "not slow and not integration"

test-integration:  ## Run integration tests (requires network / API keys)
	$(PYTHON) -m pytest tests/ -v -m "integration"

coverage:  ## Run tests with coverage report
	$(PYTHON) -m pytest tests/ --cov=agent --cov=tools --cov-report=term --cov-report=html

lint:  ## Lint with ruff
	ruff check agent tools tests
	ruff format --check agent tools tests

format:  ## Auto-format with ruff
	ruff format agent tools tests
	ruff check --fix agent tools tests

typecheck:  ## Type-check with mypy (strict)
	mypy agent tools

clean:  ## Remove build artifacts and caches
	rm -rf build dist *.egg-info .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage coverage.xml
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	find . -type d -name "*.egg-info" -prune -exec rm -rf {} +

docker:  ## Build and run the CPU docker image
	docker compose -f docker/docker-compose.yml up --build

docker-gpu:  ## Build and run the GPU docker image
	docker compose -f docker/docker-compose.yml --profile gpu up --build

docs:  ## Build the MkDocs documentation site
	$(PYTHON) -m mkdocs build --strict

docs-serve:  ## Serve docs locally
	$(PYTHON) -m mkdocs serve

serve:  ## Launch the FastAPI server
	$(PYTHON) -m agent serve --port $(PORT)

run-example:  ## Run the persona-dialogue example
	$(PYTHON) examples/02_persona_dialogue.py

release:  ## Cut a release (maintainers only): bumps version + tag
	@test -n "$(VERSION)" || (echo "Usage: make release VERSION=1.2.3" && exit 1)
	sed -i 's/__version__ = .*/__version__ = "$(VERSION)"/' agent/version.py
	git add agent/version.py CHANGELOG.md
	git commit -m "chore(release): v$(VERSION)"
	git tag "v$(VERSION)"
	@echo "Tagged v$(VERSION). Push and the CI will publish."
