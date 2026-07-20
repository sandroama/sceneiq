# sceneiq — common dev tasks

.PHONY: help install install-dev install-sam2 install-depth install-vlm test smoke api ui clean format lint typecheck

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

install: ## Install runtime deps only
	pip install -e .

install-dev: ## Install dev deps (pytest, ruff, mypy, jupyter, ui)
	pip install -e ".[dev,ui]"

install-sam2: ## Install SAM 2 helpers (Phase 2)
	pip install -e ".[sam2]"
	@echo "Now install SAM 2 itself: pip install git+https://github.com/facebookresearch/sam2.git"

install-depth: ## Install Depth Anything (Phase 4)
	pip install -e ".[depth]"

install-vlm: ## Install VLM extras (Phase 5)
	pip install -e ".[vlm]"

test: ## Run pytest
	pytest tests/ -v

smoke: ## End-to-end smoke: load test video → run baseline detector
	python scripts/run_perception_smoke.py

api: ## Run FastAPI dev server
	uvicorn sceneiq.api.main:app --reload

ui: ## Run Streamlit dashboard
	streamlit run dashboard/app.py

format: ## Auto-format with ruff
	ruff format src tests scripts dashboard

lint: ## Lint with ruff
	ruff check src tests scripts dashboard

typecheck: ## Type-check with mypy
	mypy src

clean: ## Remove build/cache artifacts
	rm -rf build dist *.egg-info .pytest_cache .ruff_cache .mypy_cache
	find . -type d -name __pycache__ -exec rm -rf {} +
