   git clone https://github.com/yourusername/blaze.git
   cd blaze
   ```

2. **Set Up Build Environment**
   ```bash
   # Install Rust toolchain
   rustup install stable
   rustup default stable
   
   # Install Python dependencies
   pip install -r requirements.txt
   ```

3. **Run Tests**
   ```bash
   # Run Rust tests
   cargo test --all
   
   # Run Python tests
   pytest tests/python -v
   ```

## Development Setup

### Building the Project

The Blaze project uses a Cargo workspace with multiple crates:

```bash
# Build all crates
cargo build --release

# Build specific crate
cargo build -p blaze-core --release

# Run in debug mode
cargo build
```

### Python Development

```bash
# Install package in development mode
cd crates/blaze-py
maturin develop --release

# Run tests
pytest tests/python -v
```

### IDE Setup

Recommended IDEs:
- **Rust**: VS Code with rust-analyzer, or IntelliJ IDEA with Rust plugin
- **Python**: VS Code with Python extension, or PyCharm Professional

### Linting and Formatting

**Rust:**
```bash
# Run clippy
cargo clippy --all -- -D warnings

# Run rustfmt
cargo fmt --all
```

**Python:**
```bash
# Run ruff
ruff check python/blaze

# Run black
black python/blaze

# Run mypy
mypy python/blaze
```

## Project Structure

```
blaze/
├── crates/
│   ├── blaze-core/        # Core IR and tensor types
│   ├── blaze-compiler/    # Graph optimization passes
│   ├── blaze-runtime/     # CPU execution engine
│   ├── blaze-serialize/   # Model serialization
│   ├── blaze-quantize/    # Quantization support
│   └── blaze-py/          # Python bindings (PyO3)
├── python/
│   └── blaze/           # Python package (session, export, benchmark)
├── benchmarks/
│   ├── models/            # Benchmark models (MLP, CNN, ResNet)
│   └── run_benchmark.py   # Benchmark runner
├── tests/
│   ├── rust/              # Rust unit tests
│   └── python/             # Python integration tests
├── examples/               # Example usage and tutorials
└── Cargo.toml              # Workspace configuration
```

## Coding Standards

### Rust Code Style

Follow these conventions for Rust code:

1. **Use `cargo fmt`** - Format code before committing
2. **Clippy Lints** - Address clippy warnings
3. **Error Handling** - Use `Result<T>` for fallible operations
4. **Documentation** - Document public APIs with `///`
5. **Naming**:
   - Use `snake_case` for variables and functions
   - Use `PascalCase` for types and traits
   - Use `SCREAMING_SNAKE_CASE` for constants

Example:
```rust
/// Performs matrix multiplication with optimization
pub fn matmul_optimized(
    input_a: &TensorView,
    input_b: &TensorView,
) -> Result<Tensor> {
    let output = input_a.matmul(input_b)?;
    Ok(output)
}
```

### Python Code Style

Follow PEP 8 guidelines:

1. **Type Hints** - Always include type hints for functions
2. **Docstrings** - Use Google style docstrings
3. **Naming**:
   - Use `snake_case` for variables and functions
   - Use `PascalCase` for classes
4. **Imports** - Group imports: stdlib → third-party → local
5. **Error Handling** - Use specific exceptions, don't catch generic `Exception`

Example:
```python
def run_inference(
    session: Session,
    input_data: np.ndarray,
    warmup_runs: int = 10,
    timed_runs: int = 100
) -> float:
    """
    Run inference with warmup and timed measurements.
    
    Args:
        session: Blaze inference session
        input_data: Input tensor as numpy array
        warmup_runs: Number of warmup iterations
        timed_runs: Number of timed iterations
    
    Returns:
        Average latency in milliseconds
    """
    if warmup_runs < 1:
        raise ValueError("warmup_runs must be at least 1")
    
    # Warmup phase
    for _ in range(warmup_runs):
        _ = session.run(input_data)
    
    # Timed phase
    start_time = time.perf_counter()
    for _ in range(timed_runs):
        _ = session.run(input_data)
    end_time = time.perf_counter()
    
    return (end_time - start_time) / timed_runs * 1000
```

### Architecture Guidelines

**Rust:**
- Prefer composition over inheritance
- Use traits for shared behavior
- Keep functions focused and small (<50 lines when possible)
- Use `Arc<T>` for thread-safe shared references
- Avoid `unwrap()` on `Result` except in tests

**Python:**
- Use dataclasses for data structures
- Use type hints for all function parameters
- Keep modules focused and cohesive
- Use context managers for resource management
- Prefer `typing` over `typing_extensions`

## Testing

### Test Coverage

We aim for high test coverage:
- Rust: >80% coverage
- Python: >75% coverage

### Running Tests

**Rust:**
```bash
# Run all tests
cargo test --all

# Run with output
cargo test --all -- --nocapture

# Run specific test
cargo test -p blaze-core --lib::test_linear

# Run with coverage
cargo tarpaulin --out Html --verbose
```

**Python:**
```bash
# Run all tests
pytest tests/python -v

# Run specific test
pytest tests/python/test_export.py::test_export_simple_model -v

# Run with coverage
pytest tests/python --cov=python/blaze --cov-report=html
```

### Writing Tests

**Rust Tests:**
- Place unit tests in `src/` directories alongside the code they test
- Name test files as `<module>_test.rs`
- Use `#[test]` attribute for test functions
- Use assertions from `assert!` macro
- Test both success and failure cases

Example:
```rust
#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_tensor_add() {
        let a = Tensor::zeros(vec![2, 2]).unwrap();
        let b = Tensor::ones(vec![2, 2]).unwrap();
        let result = a.add(&b).unwrap();
        
        assert_eq!(result.shape(), vec![2, 2]);
        assert_eq!(result.to_vec(), vec![1.0, 1.0, 1.0, 1.0]);
    }
    
    #[test]
    #[should_panic(expected = "Shape mismatch")]
    fn test_tensor_add_shape_mismatch() {
        let a = Tensor::zeros(vec![2, 2]).unwrap();
        let b = Tensor::ones(vec![3, 2]).unwrap();
        let _ = a.add(&b);
    }
}
```

**Python Tests:**
- Place tests in `tests/python/` directory
- Name test files as `test_<module>.py`
- Use pytest fixtures for common setup
- Use descriptive test names
- Test edge cases and error conditions

Example:
```python
import pytest
import numpy as np
from blaze import Session

@pytest.fixture
def sample_session():
    """Fixture providing a test session."""
    # In real implementation, this would create and load a test model
    pass

def test_inference_with_valid_input(sample_session):
    """Test inference with valid input data."""
    session = sample_session()
    input_data = np.random.randn(1, 3, 224, 224).astype(np.float32)
    
    # Run inference (should succeed)
    output = session.run(input_data)
    
    assert output is not None
    assert output.shape[0] == 1
    assert output.shape[1] == 3
    assert output.shape[2] == 224
    assert output.shape[3] == 224

def test_inference_with_invalid_shape(sample_session):
    """Test that invalid input shape raises appropriate error."""
    session = sample_session()
    input_data = np.random.randn(1, 10, 224).astype(np.float32)
    
    # Should raise error for wrong input shape
    with pytest.raises(ValueError):
        session.run(input_data)
```

## Pull Request Process

### Before Submitting

1. **Update Your Branch**
   ```bash
   git fetch origin
   git rebase origin/main
   ```

2. **Run Tests**
   ```bash
   cargo test --all
   pytest tests/python -v
   ```

3. **Format Code**
   ```bash
   cargo fmt --all
   black python/blaze
   ```

4. **Check for Linting Errors**
   ```bash
   cargo clippy --all -- -D warnings
   ruff check python/blaze
   ```

### PR Guidelines

- **Size**: Keep PRs focused and reasonably small
  - Bug fixes: single commit
  - New features: 1-3 commits
  - Refactoring: single commit
  
- **Description**: Provide a clear and concise description
  - Use imperative mood: "Add", "Fix", "Update" (not "Adds", "Fixes")
  - Explain why the change is needed
  - Reference related issues if applicable

Example PR Title:
```
Add INT8 quantization support for export

- Implement symmetric and asymmetric quantization
- Support per-channel quantization for convolution layers
- Add compression options for exported models
- Fixes #42
```

### PR Checklist

Before submitting, ensure your PR:

- [ ] Includes tests for new functionality
- [ ] All tests pass locally
- [ ] Code follows style guidelines
- [ ] Documentation is updated
- [ ] Commit messages are clear
- [ ] PR description explains changes

### Commit Message Convention

```
<category>: <short description>

<more detailed description>

- <bullet point 1>
- <bullet point 2>
- <bullet point 3>

Closes #<issue_number>
```

Examples:

**Feature addition:**
```
feat(export): Add FP16 quantization support

- Add FP16 dtype to quantization scheme
- Implement conversion logic for f32 -> f16
- Update export module to support FP16
- Add tests for FP16 quantization
```

**Bug fix:**
```
fix(conv): Fix convolution with stride > kernel size

- Correct padding calculation for stride cases
- Fix out-of-bounds memory access
- Add test cases for edge conditions
```

**Refactoring:**
```
refactor(core): Improve error handling consistency

- Use custom Result types instead of strings
- Add error context with source locations
- Update error messages to be more helpful
```

## Reporting Bugs

### Security Vulnerabilities

If you discover a security vulnerability, please **DO NOT** create a public issue. Instead:

1. Email us privately at security@blaze.ai
2. Include details about the vulnerability
3. Provide steps to reproduce
4. If applicable, include a suggested fix

### Bug Reports

For non-security bugs, please:

1. **Search existing issues** first
2. **Use the issue template** (see below)
3. **Provide minimal reproduction case**
4. **Include environment details** (OS, Rust/Python versions, etc.)

### Issue Template

```markdown
## Bug Description
<!-- Clearly and concisely describe the bug -->

**To Reproduce**
<!-- Steps to reproduce the bug:
1.
2.
3. -->

**Expected Behavior**
<!-- What should happen -->

**Actual Behavior**
<!-- What actually happens -->

**Environment**
- OS: [e.g., Ubuntu 22.04, macOS 14.0, Windows 11]
- Rust version: [e.g., 1.70.0]
- Python version: [e.g., 3.11.0]
- PyTorch version: [if applicable]

**Additional Context**
<!-- Any other relevant information -->
```

## Feature Requests

We welcome feature requests! Before submitting one:

1. **Check if it's already planned** - Review the roadmap in README.md
2. **Check existing issues** - Search for similar requests
3. **Provide clear use cases** - Explain why you need this feature
4. **Consider the trade-offs** - Be realistic about complexity and impact

### Feature Request Template

```markdown
## Feature Description
<!-- Clearly describe the feature you want -->

## Motivation
<!-- Why would this feature be useful? -->
<!-- What problems would it solve? -->

## Proposed Solution
<!-- How do you envision this feature being implemented? -->
<!-- Include any technical considerations -->

## Alternatives Considered
<!-- What other approaches did you consider? -->
<!-- Why did you choose this approach? -->

## Additional Context
<!-- Links to related issues, discussions, or references -->
```

## Project-Specific Guidelines

### Adding New Operations

When adding a new neural network operation:

1. **Implement in IR** (`blaze-core/src/ir/`)
   - Add variant to `OpType` enum
   - Implement `name()` method
   - Add `num_inputs()` and `num_outputs()` methods

2. **Implement Operation** (`blaze-core/src/ops/`)
   - Create module file (e.g., `activation.rs`, `conv.rs`)
   - Implement `ExecutableOp` trait
   - Implement `execute()` method
   - Implement `infer_output_shapes()` method

3. **Add to Compiler** (`blaze-compiler/`)
   - Add optimization passes if applicable
   - Ensure operation is supported by type inference

4. **Add Python Bindings** (`blaze-py/`)
   - Add wrapper for operation if needed for direct Python access
   - Update documentation

### Adding Python Bindings

When adding new Python functionality:

1. **Use PyO3** - Follow PyO3 best practices
2. **Error Handling** - Convert Rust errors to Python exceptions
3. **Type Hints** - Provide complete type hints
4. **Documentation** - Add docstrings following Google style
5. **Testing** - Write Python tests for the bindings

### Adding Benchmarks

When adding new benchmark models:

1. **Keep Models Simple** - Focus on testing specific operations
2. **Document Model Architecture** - Comment layers and their purposes
3. **Make Reproducible** - Use random seeds for consistent testing
4. **Measure Multiple Runs** - Include warmup and multiple timed runs
5. **Compare Across Frameworks** - Test against PyTorch, TorchScript, ONNX if applicable

## Documentation

### Code Documentation

- **Public APIs** must have `///` doc comments in Rust
- **Python APIs** must have Google-style docstrings
- **Complex operations** should include usage examples
- **Module-level docs** should include an overview and examples

### README Updates

When adding new features:
1. **Update the README.md** - Add the new feature
2. **Update the Roadmap** - Mark features as implemented
3. **Add Examples** - If appropriate, add example code to `examples/`
4. **Update CHANGELOG.md** - Document significant changes

## Getting Help

### Questions About Contribution Process

- **Where do I ask general questions?** - Use GitHub Discussions
- **Where do I ask for help with a PR?** - Comment on the PR itself
- **How do I report urgent issues?** - Contact maintainers directly (see README.md)
- **Where can I find design discussions?** - Check GitHub Issues and Discussions

### Technical Questions

For technical questions about implementation:

- **Rust-specific**: Ask in `#rust-lang` on Discord or in Rust forums
- **PyO3-specific**: Check PyO3 documentation and examples
- **ML/Compiler**: Check papers and existing compilers (TVM, MLIR, XLA)
- **Performance**: Consult profiling guides and optimization resources

### Resources

- **Rust Book**: https://doc.rust-lang.org/book/
- **PyO3 User Guide**: https://pyo3.rs/
- **Rust Compiler Development**: https://rustc-dev-guide.rust-lang.org/
- **ONNX Specification**: https://onnx.ai/onnx/
- **NumPy Documentation**: https://numpy.org/doc/

## Recognition

We want to recognize and appreciate all contributions! Contributors who make significant impacts on the project will be recognized in our release notes.

### Becoming a Maintainer

Active contributors with a history of high-quality submissions may be invited to become maintainers. Maintainainers have additional responsibilities including:
- Reviewing and merging PRs
- Managing releases
- Handling security issues
- Guiding project direction

## License

By contributing to Blaze, you agree that your contributions will be licensed under both the MIT License and Apache License 2.0, as specified in the project repository. You retain copyright to your contributions while granting the project the rights to use, modify, and distribute them under these licenses.

## Questions?

If you have questions about contributing that aren't covered here, please:

1. **Check the documentation** - README.md and inline code comments
2. **Search existing issues** - Your question may have been answered
3. **Open a discussion** - For topics that don't fit in an issue
4. **Contact maintainers** - For urgent matters (see README.md for contact info)

---

**Thank you for contributing to Blaze!** 🚀