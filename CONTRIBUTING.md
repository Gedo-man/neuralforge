# Contributing to NeuralForge

Thank you for your interest in contributing to NeuralForge! This document provides guidelines for contributing to the project.

## Table of Contents
- [Code of Conduct](#code-of-conduct)
- [Getting Started](#getting-started)
- [Development Workflow](#development-workflow)
- [Code Style](#code-style)
- [Testing](#testing)
- [Pull Request Process](#pull-request-process)

## Code of Conduct

- Be respectful and inclusive
- Focus on constructive feedback
- Help maintain a welcoming environment

## Getting Started

### Prerequisites
- Python 3.10 or higher
- Git
- Virtual environment tool (`venv` or `conda`)

### Setup Development Environment

```bash
# Clone the repository
git clone <repo-url>
cd AIModelCore__Autograd-Transformer-Optimization

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate   # Windows

# Install dependencies
make install
make install-dev

# Install pre-commit hooks
make pre-commit-install

# Run tests to verify setup
make test
```

## Development Workflow

1. **Create a feature branch**
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. **Make your changes**
   - Write code following the style guide
   - Add tests for new features
   - Update documentation

3. **Test your changes**
   ```bash
   make test
   make lint
   ```

4. **Commit with conventional commits**
   ```bash
   git commit -m "feat: add new activation function"
   git commit -m "fix: correct gradient calculation in ReLU"
   git commit -m "docs: update README with new examples"
   ```

   Commit types:
   - `feat`: New feature
   - `fix`: Bug fix
   - `docs`: Documentation changes
   - `test`: Adding or updating tests
   - `refactor`: Code refactoring
   - `perf`: Performance improvements
   - `chore`: Maintenance tasks

5. **Push and create pull request**
   ```bash
   git push origin feature/your-feature-name
   ```

## Code Style

We follow PEP 8 with these tools:

- **Formatter**: [Black](https://black.readthedocs.io/) (line length: 100)
- **Import sorting**: [isort](https://pycqa.github.io/isort/)
- **Linter**: [Ruff](https://github.com/astral-sh/ruff)
- **Type checker**: [mypy](http://mypy-lang.org/)

Run formatting and linting:
```bash
make format  # Auto-format code
make lint    # Check for issues
```

### Code Guidelines

1. **Docstrings**: Use Google-style docstrings
   ```python
   def backward(self, grad_output: np.ndarray) -> np.ndarray:
       """Backward pass for the operation.
       
       Args:
           grad_output: Gradient from the next layer
           
       Returns:
           Gradient with respect to input
       """
   ```

2. **Type hints**: Add type hints to all functions
   ```python
   def forward(self, x: Tensor, training: bool = False) -> Tensor:
   ```

3. **Naming conventions**:
   - Classes: `PascalCase`
   - Functions/methods: `snake_case`
   - Constants: `UPPER_SNAKE_CASE`
   - Private: prefix with `_`

## Testing

### Running Tests

```bash
# Run all tests
make test

# Run specific test file
pytest tests/test_ops.py -v

# Run with coverage
pytest tests/ --cov=neuralforge --cov-report=html
```

### Writing Tests

1. Place tests in `tests/` directory
2. Name test files `test_*.py`
3. Name test functions `test_*`
4. Use descriptive test names

Example:
```python
def test_relu_forward_preserves_positive():
    """ReLU should preserve positive values and zero negatives."""
    x = Tensor([[-1, 0, 1, 2]])
    relu = ReLU()
    out = relu(x)
    assert np.allclose(out.data, [[0, 0, 1, 2]])
```

### Test Guidelines

- Test edge cases (empty input, zeros, negative values)
- Test numerical correctness against PyTorch
- Use parametrized tests for multiple inputs
- Add gradient checks for new operations

## Pull Request Process

1. **Ensure CI passes**
   - All tests pass
   - Code coverage remains above 80%
   - Linting checks pass
   - Type checking passes

2. **Update documentation**
   - Update README if adding features
   - Add docstrings to new functions
   - Update examples if needed

3. **Write descriptive PR description**
   - What does this PR do?
   - Why is it needed?
   - How was it tested?
   - Any breaking changes?

4. **Request review**
   - Tag relevant reviewers
   - Respond to feedback
   - Make requested changes

5. **Squash and merge**
   - Once approved, PR will be squashed and merged

## Adding New Operations

When adding a new operation to `ops.py`:

1. Implement forward pass
2. Implement backward pass with correct gradients
3. Add to Tensor class if needed
4. Write unit tests
5. Add gradient check test
6. Add PyTorch parity test
7. Update documentation
8. Add example usage

Example structure:
```python
class NewOp:
    def __call__(self, x: Tensor) -> Tensor:
        out = Tensor(
            self.forward(x.data),
            requires_grad=x.requires_grad,
            _children=(x,),
            _op='newop'
        )
        
        def _backward():
            if x.requires_grad:
                x.grad += self.backward(out.grad)
        
        out._backward = _backward
        return out
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        # Implementation
        pass
    
    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        # Gradient computation
        pass
```

## Questions?

- Open an issue for bug reports or feature requests
- Start a discussion for questions or design discussions
- Check existing issues and PRs before creating new ones

Thank you for contributing to NeuralForge!
