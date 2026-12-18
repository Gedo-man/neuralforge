.PHONY: help install test lint format clean docker run benchmark docs

help:  ## Show this help message
	@echo "NeuralForge - Makefile Commands"
	@echo "================================"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

install:  ## Install dependencies in virtual environment
	python -m venv .venv
	. .venv/bin/activate && pip install --upgrade pip
	. .venv/bin/activate && pip install -r requirements.txt
	. .venv/bin/activate && pip install -e .

install-dev:  ## Install development dependencies
	. .venv/bin/activate && pip install pytest pytest-cov ruff mypy black isort pre-commit

test:  ## Run tests with coverage
	. .venv/bin/activate && pytest tests/ -v --cov=neuralforge --cov-report=term --cov-report=html

test-parity:  ## Run PyTorch parity tests
	. .venv/bin/activate && pytest tests/test_parity.py -v

lint:  ## Run linting checks
	. .venv/bin/activate && ruff check neuralforge/ examples/ tests/
	. .venv/bin/activate && mypy neuralforge/ --ignore-missing-imports

format:  ## Format code with black and isort
	. .venv/bin/activate && black neuralforge/ examples/ tests/
	. .venv/bin/activate && isort neuralforge/ examples/ tests/

clean:  ## Clean cache and build artifacts
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	rm -rf build/ dist/ .pytest_cache/ .coverage htmlcov/

docker-build:  ## Build Docker image
	docker build -t neuralforge:latest .

docker-run:  ## Run Docker container
	docker-compose up -d

docker-stop:  ## Stop Docker containers
	docker-compose down

docker-logs:  ## Show Docker logs
	docker-compose logs -f

benchmark:  ## Run performance benchmarks
	. .venv/bin/activate && python benchmarks/systems_benchmark.py
	. .venv/bin/activate && python benchmarks/optimizer_study.py

train-mnist:  ## Train MLP on MNIST
	. .venv/bin/activate && python examples/train_mnist.py

train-cifar:  ## Train ResNet on CIFAR-10
	. .venv/bin/activate && python examples/train_cifar10.py

train-shakespeare:  ## Train mini-GPT on Shakespeare
	. .venv/bin/activate && python examples/train_shakespeare.py

demo:  ## Run full research demo
	. .venv/bin/activate && python NeuralForge_Deep_Dive.py

mlflow:  ## Start MLflow tracking server
	. .venv/bin/activate && mlflow ui --host 0.0.0.0 --port 5000

jupyter:  ## Start Jupyter notebook
	. .venv/bin/activate && jupyter notebook

docs:  ## Generate documentation
	. .venv/bin/activate && cd docs && make html

pre-commit-install:  ## Install pre-commit hooks
	. .venv/bin/activate && pre-commit install

pre-commit-run:  ## Run pre-commit hooks on all files
	. .venv/bin/activate && pre-commit run --all-files
