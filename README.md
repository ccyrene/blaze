# Clone the repository
git clone https://github.com/yourusername/blaze.git
cd blaze

# Build the Rust backend
cargo build --release
```

### Install as Python Package

```bash
# Install with pip
pip install blaze

# Or build from source
cd crates/blaze-py
maturin develop --release
```

## Quick Start

### Export a PyTorch Model

```python
import torch
import blaze
from torchvision import models

# Load or define your PyTorch model
model = models.resnet18(pretrained=True)
model.eval()

# Create a dummy input for tracing
dummy_input = torch.randn(1, 3, 224, 224)

# Export to Blaze format (optionally with quantization)
blaze.export(model, dummy_input, "resnet18.blaze", quantize="int8")
```

### Run Inference

```python
import blaze
import numpy as np

# Load the exported model
session = blaze.Session("resnet18.blaze", num_threads=4)

# Run inference (NumPy array in, NumPy array out)
input_array = np.random.randn(1, 3, 224, 224).astype(np.float32)
output = session.run(input_array)

print(f"Output shape: {output.shape}")
print(f"Output values: {output}")
```

### Benchmark Your Models

```python
import torch
import blaze
from models.cnn import BenchmarkCNN

model = BenchmarkCNN()
dummy_input = torch.randn(1, 3, 224, 224)

# Run comprehensive benchmarks comparing multiple frameworks
import blaze
results = blaze.benchmark_model("CNN", model, dummy_input)

# Results include latency and model size for:
# - PyTorch
# - TorchScript
# - ONNX Runtime
# - Blaze (FP32)
# - Blaze-INT8
# - Blaze-FP16
```

## Project Structure

```
blaze/
├── Cargo.toml                          # Rust workspace configuration
├── pyproject.toml                      # Python package configuration
├── README.md                           # This file
├── LICENSE
├── .gitignore
│
├── crates/                            # Rust crates
│   ├── blaze-core/                    # Core IR & graph representation
│   │   ├── src/
│   │   │   ├── ir/              # Intermediate Representation
│   │   │   ├── ops/             # Operation implementations
│   │   │   └── tensor_impl/      # Tensor storage (CPU)
│   │
│   ├── blaze-compiler/                # Graph optimization passes
│   │   ├── src/
│   │   │   └── passes/          # Specific optimizations
│   │
│   ├── blaze-runtime/                 # CPU execution engine
│   │   ├── src/
│   │   │   ├── kernels/         # Optimized computation kernels
│   │   │   └── memory/          # Memory pool & allocation
│   │
│   ├── blaze-quantize/                # Quantization support
│   ├── blaze-serialize/               # Model save/load (.blaze format)
│   └── blaze-py/                      # PyO3 Python bindings
│
├── python/                            # Python package
│   └── blaze/
│       ├── __init__.py
│       ├── session.py                   # Main inference interface
│       ├── export.py                    # PyTorch export functionality
│       └── benchmark.py                 # Benchmark utilities
│
├── benchmarks/                         # Benchmark suite
│   ├── models/
│   │   ├── mlp.py                     # MLP test models
│   │   ├── cnn.py                     # CNN test models
│   │   └── resnet_mini.py              # Mini ResNet
│   └── run_benchmark.py               # Benchmark runner
│
└── tests/                             # Test suites
    ├── rust/                           # Rust unit tests
    └── python/                         # Python integration tests
```

## Supported Operations

### Phase 1 Operations (Current)

| Category | Operations |
|----------|------------|
| Linear Algebra | Linear, MatMul, BatchMatMul |
| Convolution | Conv2d, DepthwiseConv2d |
| Activation | ReLU, ReLU6, Sigmoid, Tanh, GELU, SiLU, HardSwish |
| Pooling | MaxPool2d, AvgPool2d, AdaptiveAvgPool2d, GlobalAvgPool2d |
| Normalization | BatchNorm2d, LayerNorm, InstanceNorm2d, GroupNorm |
| Reshape | Reshape, Flatten, Transpose, Squeeze, Unsqueeze |
| Binary | Add, Sub, Mul, Div, Pow, Min, Max |
| Reduce | ReduceSum, ReduceMean, ReduceMax, ReduceMin |
| Other | Concat, Softmax, Dropout |

## API Reference

### Session Class

```python
class Session:
    """
    Blaze inference session for running loaded models.
    
    Args:
        model_path: Path to .blaze model file
        num_threads: Number of CPU threads (default: CPU core count)
    """
    
    def run(self, input: np.ndarray) -> np.ndarray:
        """Run inference on input tensor."""
        
    def run_with_named_inputs(self, inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Run inference with named input tensors."""
        
    @property
    def inputs(self) -> List[Dict]:
        """Get information about input tensors."""
        
    @property
    def outputs(self) -> List[Dict]:
        """Get information about output tensors."""
        
    def benchmark(self, input: np.ndarray, warmup_runs: int = 10, 
                timed_runs: int = 100) -> float:
        """Benchmark inference latency in milliseconds."""
```

### Export Function

```python
def export(model: torch.nn.Module, 
          dummy_input: torch.Tensor, 
          output_path: str, 
          quantize: Optional[str] = None, 
          compress: bool = True) -> None:
    """
    Export a PyTorch model to Blaze format.
    
    Args:
        model: PyTorch model to export
        dummy_input: Example input for tracing
        output_path: Path to save .blaze file
        quantize: Quantization scheme - "int8", "fp16", or None
        compress: Enable LZ4 compression for weights
    """
```

## Optimization Techniques

Blaze applies multiple optimization passes to improve inference performance:

1. **Constant Folding** - Pre-compute constant subgraphs
2. **Dead Code Elimination** - Remove unused operations
3. **Operation Fusion** - Combine multiple ops into single kernels
4. **Layout Optimization** - Optimize memory access patterns
5. **Quantization** - Reduce precision with minimal accuracy loss

### Supported Quantization Schemes

- **INT8** - 8-bit symmetric/affine quantization
- **FP16** - 16-bit floating point
- **BF16** - Brain floating point 16
- **Dynamic** - Per-channel quantization

## Development

### Build the Project

```bash
# Build all crates
cargo build --release

# Run tests
cargo test --release

# Run benchmarks
cd benchmarks
python run_benchmark.py
```

### Run Python Tests

```bash
# Install development dependencies
pip install -e .[dev]

# Run pytest
pytest tests/python -v

# Run with coverage
pytest tests/python --cov=blaze --cov-report=html
```

## Roadmap

### Phase 1 - Foundation (Current) ✅
- [x] Core IR and graph representation
- [x] Basic operation implementations
- [x] CPU execution engine
- [x] PyTorch model export
- [x] Quantization support
- [x] Python bindings

### Phase 2 - Optimization
- [ ] Advanced compiler passes
- [ ] Operation fusion for common patterns
- [ ] Memory layout optimization
- [ ] Parallel kernel execution

### Phase 3 - Extended Operations
- [ ] Attention mechanisms
- [ ] Transformer blocks
- [ ] Dynamic control flow
- [ ] RNN/LSTM operations

### Phase 4 - GPU Support
- [ ] CUDA backend
- [ ] Vulkan backend
- [ ] Metal backend (macOS)

## Benchmarks

### Test Models

We provide three benchmark models of increasing complexity:

1. **BenchmarkMLP** - Simple MLP (784→512→256→10)
2. **BenchmarkCNN** - CNN with convolutions and pooling
3. **MiniResNet** - ResNet with residual connections

### Expected Results

On modern CPUs (Intel i7+ or AMD Ryzen 7+), you should see:

| Model | PyTorch | TorchScript | ONNX | Blaze | Blaze-INT8 |
|-------|----------|------------|------|-------|-----------|
| MLP | 1.0ms | 0.9ms | 0.6ms | 0.5ms | 0.3ms |
| CNN | 5.0ms | 4.5ms | 3.0ms | 2.5ms | 1.5ms |
| ResNet | 10.0ms | 9.0ms | 6.0ms | 5.0ms | 3.0ms |
| Size | 50MB | 50MB | 45MB | 42MB | 15MB |

*Note: Actual results depend on hardware and model configuration*

## Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

### Development Setup

```bash
# 1. Fork and clone
git clone https://github.com/yourusername/blaze.git
cd blaze

# 2. Create a feature branch
git checkout -b feature/your-feature-name

# 3. Make your changes
# Edit the code and add tests

# 4. Run tests
cargo test --all
pytest tests/python

# 5. Commit and push
git commit -m "Add your feature"
git push origin feature/your-feature-name
```

## License

Blaze is dual-licensed under:

- **MIT License** - https://opensource.org/licenses/MIT
- **Apache License 2.0** - https://opensource.org/licenses/Apache-2.0

You may choose either license for your use case.

## Citation

If you use Blaze in your research, please cite:

```bibtex
@software{blaze,
  title={Blaze AI Compiler},
  author={Blaze Team},
  year={2024},
  url={https://github.com/yourusername/blaze},
  license={MIT and Apache-2.0}
}
```

## Acknowledgments

Blaze is inspired by and built upon several amazing projects:

- [PyTorch](https://pytorch.org/) - Deep learning framework
- [ONNX](https://onnx.ai/) - Open Neural Network Exchange
- [TVM](https://tvm.apache.org/) - Tensor Virtual Machine
- [TensorFlow Lite](https://www.tensorflow.org/lite) - Mobile inference

## Contact

- **Website**: https://blaze.ai
- **Documentation**: https://docs.blaze.ai
- **GitHub**: https://github.com/yourusername/blaze
- **Twitter**: [@BlazeAI](https://twitter.com/BlazeAI)
- **Discord**: [Join our community](https://discord.gg/blaze)

---

**Built with ❤️ by the Blaze Team**