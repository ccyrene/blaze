"""Blaze AI Compiler - High Performance Neural Network Inference

Blaze is a high-performance AI compiler that provides:
- Easy PyTorch model export
- Optimized CPU inference
- Model compression via quantization
- Zero-copy NumPy integration

Example:
    >>> import torch
    >>> import blaze
    >>>
    >>> # Export PyTorch model
    >>> model = MyModel()
    >>> dummy_input = torch.randn(1, 3, 224, 224)
    >>> blaze.export(model, dummy_input, "my_model.blaze", quantize="int8")
    >>>
    >>> # Load and run inference
    >>> session = blaze.Session("my_model.blaze", num_threads=4)
    >>> import numpy as np
    >>> input_array = np.random.randn(1, 3, 224, 224).astype(np.float32)
    >>> output = session.run(input_array)
    >>>
    >>> # Benchmark inference latency
    >>> latency_ms = session.benchmark(input_array, warmup_runs=10, timed_runs=100)
    >>> print(f"Average latency: {latency_ms:.3f} ms")
"""

from .benchmark import BenchmarkSuite
from .export import export
from .session import Session, __build_info__, __version__

__all__ = [
    "Session",
    "export",
    "BenchmarkSuite",
    "__version__",
    "__build_info__",
]

# Module-level docstring
__doc__ = __doc__

# Version information
__version_info__ = {
    "version": __version__,
    "build_info": __build_info__,
}


def get_version():
    """Get the Blaze version as a string."""
    return __version__


def get_build_info():
    """Get detailed build information."""
    return __build_info__


def print_version():
    """Print Blaze version and build information."""
    print(f"Blaze AI Compiler v{__version__}")
    print(__build_info__)
