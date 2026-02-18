"""
Blaze Benchmark Utilities

This module provides comprehensive benchmarking utilities for comparing
different ML inference frameworks including PyTorch, TorchScript, ONNX,
and Blaze.

Features:
- Latency measurement with warmup
- Throughput measurement
- Memory usage tracking
- Result aggregation and statistics
- Comparison utilities between frameworks
"""

import gc
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import psutil


@dataclass
class BenchmarkResult:
    """Results from a single benchmark run."""

    framework: str
    model_name: str
    latency_ms: float
    throughput_samples_per_sec: float
    memory_mb: float
    accuracy: Optional[float] = None
    timestamp: float = 0.0


@dataclass
class BenchmarkConfig:
    """Configuration for benchmark runs."""

    warmup_runs: int = 10
    timed_runs: int = 100
    batch_size: int = 1
    num_threads: Optional[int] = None
    device: str = "cpu"


class BenchmarkSuite:
    """
    Comprehensive benchmark suite for comparing inference frameworks.

    This class provides utilities to:
    1. Run inference benchmarks with warmup
    2. Measure latency, throughput, and memory
    3. Compare results across frameworks
    4. Generate reports and statistics
    """

    def __init__(self, name: str = "benchmark"):
        self.name = name
        self.results: List[BenchmarkResult] = []
        self.config = BenchmarkConfig()
        self._setup_process()

    def _setup_process(self):
        """Setup process for consistent measurements."""
        # Set high priority for consistent measurements
        import os

        if hasattr(os, "setpriority"):
            try:
                import psutil

                p = psutil.Process(os.getpid())
                p.nice(psutil.HIGH_PRIORITY_CLASS)
            except:
                pass

    def set_config(self, **kwargs):
        """Update benchmark configuration.

        Args:
            warmup_runs: Number of warmup iterations
            timed_runs: Number of measured iterations
            batch_size: Batch size for throughput measurement
            num_threads: Number of threads to use
            device: Device to run on ("cpu" or "cuda")
        """
        for key, value in kwargs.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)

    def measure_latency(
        self, inference_fn: Callable[[], Any], input_data: Any
    ) -> Tuple[float, float]:
        """
        Measure inference latency with warmup.

        Args:
            inference_fn: Function that runs inference
            input_data: Input data for inference

        Returns:
            Tuple of (avg_latency_ms, std_dev_ms)
        """
        # Warmup runs
        for _ in range(self.config.warmup_runs):
            _ = inference_fn(input_data)

        # Force garbage collection before timed runs
        gc.collect()

        # Timed runs
        latencies = []
        for _ in range(self.config.timed_runs):
            start = time.perf_counter()
            _ = inference_fn(input_data)
            end = time.perf_counter()

            latencies.append((end - start) * 1000)  # Convert to ms

        latencies = np.array(latencies)

        avg_latency = float(np.mean(latencies))
        std_latency = float(np.std(latencies))

        return avg_latency, std_latency

    def measure_throughput(self, inference_fn: Callable[[], Any], input_data: Any) -> float:
        """
        Measure throughput in samples per second.

        Args:
            inference_fn: Function that runs inference
            input_data: Input data (will be batched)

        Returns:
            Throughput in samples per second
        """
        batch_size = self.config.batch_size

        # Warmup
        for _ in range(self.config.warmup_runs):
            _ = inference_fn(input_data)

        gc.collect()

        # Measure throughput
        start = time.perf_counter()
        for _ in range(self.config.timed_runs):
            _ = inference_fn(input_data)

        end = time.perf_counter()
        total_time = end - start

        total_samples = self.config.timed_runs * batch_size
        throughput = total_samples / total_time

        return throughput

    def measure_memory(self) -> float:
        """
        Measure current memory usage in MB.

        Returns:
            Memory usage in MB
        """
        process = psutil.Process()
        mem_info = process.memory_info()

        # Use RSS for memory measurement
        return mem_info.rss / (1024 * 1024)  # Convert bytes to MB

    def run_single_benchmark(
        self, framework_name: str, model: Any, input_data: Any, inference_fn: Callable[[], Any]
    ) -> BenchmarkResult:
        """
        Run a complete benchmark for a single framework and model.

        Args:
            framework_name: Name of the framework being benchmarked
            model: The model instance
            input_data: Input data for inference
            inference_fn: Function to run inference

        Returns:
            BenchmarkResult with measurements
        """
        # Measure latency
        avg_latency, std_latency = self.measure_latency(inference_fn, input_data)

        # Measure throughput (if batch size > 1)
        if self.config.batch_size > 1:
            throughput = self.measure_throughput(inference_fn, input_data)
        else:
            throughput = 1.0 / avg_latency  # samples per second

        # Measure memory
        memory_before = self.measure_memory()
        _ = inference_fn(input_data)
        memory_after = self.measure_memory()
        memory_used = memory_after - memory_before

        result = BenchmarkResult(
            framework=framework_name,
            model_name=model.__class__.__name__
            if hasattr(model, "__class__")
            else str(type(model)),
            latency_ms=avg_latency,
            throughput_samples_per_sec=throughput,
            memory_mb=max(0, memory_used),
            timestamp=time.time(),
        )

        self.results.append(result)
        return result

    def run_comparison(
        self, frameworks: Dict[str, Dict[str, Any]], model_configs: Dict[str, Any], input_data: Any
    ) -> Dict[str, List[BenchmarkResult]]:
        """
        Run benchmarks comparing multiple frameworks.

        Args:
            frameworks: Dictionary of framework configurations
                {"framework_name": {"model": model, "inference_fn": fn}}
            model_configs: Dictionary of model configurations
                {"model_name": model_instance}
            input_data: Input data for all frameworks

        Returns:
            Dictionary mapping framework names to their results
        """
        results = {}

        for framework_name, framework_config in frameworks.items():
            model = framework_config["model"]
            inference_fn = framework_config["inference_fn"]

            # Run benchmark for this framework
            framework_results = []

            for model_name, model_instance in model_configs.items():
                if model_name == model_instance.__class__.__name__:
                    result = self.run_single_benchmark(
                        framework_name=framework_name,
                        model=model_instance,
                        input_data=input_data,
                        inference_fn=inference_fn,
                    )
                    framework_results.append(result)

            results[framework_name] = framework_results

        return results

    def calculate_speedup(self, baseline_framework: str, target_framework: str) -> float:
        """
        Calculate speedup of target framework relative to baseline.

        Args:
            baseline_framework: Name of baseline framework
            target_framework: Name of framework to compare

        Returns:
            Speedup factor (baseline_latency / target_latency)
        """
        baseline_results = [r for r in self.results if r.framework == baseline_framework]
        target_results = [r for r in self.results if r.framework == target_framework]

        if not baseline_results or not target_results:
            return 0.0

        avg_baseline = np.mean([r.latency_ms for r in baseline_results])
        avg_target = np.mean([r.latency_ms for r in target_results])

        if avg_target == 0:
            return float("inf")

        return avg_baseline / avg_target

    def calculate_accuracy_improvement(
        self, baseline_framework: str, target_framework: str
    ) -> float:
        """
        Calculate accuracy improvement of target framework over baseline.

        Returns:
            Accuracy improvement percentage (target_acc - baseline_acc) * 100
        """
        baseline_results = [r for r in self.results if r.framework == baseline_framework]
        target_results = [r for r in self.results if r.framework == target_framework]

        if not baseline_results or not target_results:
            return 0.0

        avg_baseline = np.mean([r.accuracy for r in baseline_results if r.accuracy is not None])
        avg_target = np.mean([r.accuracy for r in target_results if r.accuracy is not None])

        if avg_baseline == 0:
            return 0.0

        return ((avg_target - avg_baseline) / avg_baseline) * 100

    def generate_report(self) -> str:
        """
        Generate a formatted benchmark report.

        Returns:
            String containing the formatted report
        """
        lines = []
        lines.append("=" * 80)
        lines.append(f"  {self.name} - Benchmark Report")
        lines.append("=" * 80)
        lines.append("")

        # Configuration
        lines.append("Configuration:")
        lines.append(f"  Warmup runs: {self.config.warmup_runs}")
        lines.append(f"  Timed runs: {self.config.timed_runs}")
        lines.append(f"  Batch size: {self.config.batch_size}")
        lines.append(f"  Device: {self.config.device}")
        if self.config.num_threads:
            lines.append(f"  Threads: {self.config.num_threads}")
        lines.append("")

        # Results by framework
        if self.results:
            frameworks = sorted(set(r.framework for r in self.results))

            for fw in frameworks:
                fw_results = [r for r in self.results if r.framework == fw]

                if fw_results:
                    avg_latency = np.mean([r.latency_ms for r in fw_results])
                    std_latency = np.std([r.latency_ms for r in fw_results])
                    avg_throughput = np.mean([r.throughput_samples_per_sec for r in fw_results])
                    avg_memory = np.mean([r.memory_mb for r in fw_results])

                    lines.append(f"\n{fw}:")
                    lines.append(f"  Average Latency: {avg_latency:.3f} ± {std_latency:.3f} ms")
                    lines.append(f"  Throughput: {avg_throughput:.1f} samples/sec")
                    lines.append(f"  Memory: {avg_memory:.2f} MB")

        lines.append("")
        lines.append("=" * 80)

        return "\n".join(lines)

    def save_results(self, filepath: str):
        """
        Save benchmark results to a CSV file.

        Args:
            filepath: Path to save the CSV file
        """
        with open(filepath, "w") as f:
            f.write("framework,model,latency_ms,throughput_samples_per_sec,memory_mb,timestamp\n")

            for result in self.results:
                f.write(
                    f"{result.framework},{result.model_name},{result.latency_ms:.4f},"
                    f"{result.throughput_samples_per_sec:.2f},{result.memory_mb:.2f},"
                    f"{result.timestamp}\n"
                )

        print(f"Results saved to {filepath}")

    def compare_results(self, baseline_framework: str = "PyTorch") -> str:
        """
        Generate a comparison report showing speedups.

        Args:
            baseline_framework: Framework to use as baseline (default: PyTorch)

        Returns:
            Formatted comparison report
        """
        lines = []
        lines.append("\n" + "=" * 80)
        lines.append("  Speedup Comparison Report")
        lines.append("=" * 80)
        lines.append(f"\n  Baseline Framework: {baseline_framework}")
        lines.append("")

        # Calculate speedups for each framework
        frameworks = sorted(set(r.framework for r in self.results))

        for fw in frameworks:
            if fw == baseline_framework:
                continue

            speedup = self.calculate_speedup(baseline_framework, fw)
            lines.append(f"  {fw}: {speedup:.2f}x faster than {baseline_framework}")

        lines.append("")
        lines.append("=" * 80)

        return "\n".join(lines)

    def print_summary(self):
        """Print a summary of all benchmark results."""
        if not self.results:
            print("No results to display")
            return

        frameworks = sorted(set(r.framework for r in self.results))

        print("\n" + "=" * 80)
        print("  Benchmark Summary")
        print("=" * 80)
        print()

        for fw in frameworks:
            fw_results = [r for r in self.results if r.framework == fw]

            if fw_results:
                avg_latency = np.mean([r.latency_ms for r in fw_results])
                min_latency = np.min([r.latency_ms for r in fw_results])
                max_latency = np.max([r.latency_ms for r in fw_results])

                print(f"{fw}:")
                print(f"  Runs: {len(fw_results)}")
                print(f"  Avg Latency: {avg_latency:.3f} ms")
                print(f"  Min Latency: {min_latency:.3f} ms")
                print(f"  Max Latency: {max_latency:.3f} ms")
                print()

        print("=" * 80)


def create_pytorch_inference_fn(model, device="cpu"):
    """Create a PyTorch inference function."""
    import torch

    def inference_fn(input_data):
        with torch.no_grad():
            model.eval()
            if device == "cuda":
                model = model.cuda()
                input_data = input_data.cuda()
            return model(input_data)

    return inference_fn


def create_onnx_inference_fn(session):
    """Create an ONNX Runtime inference function."""

    def inference_fn(input_data):
        import numpy as np

        input_name = session.get_inputs()[0].name
        onnx_input = {input_name: input_data}

        outputs = session.run(None, onnx_input)
        return outputs

    return inference_fn


def compare_pytorch_torchscript(model, dummy_input, warmup=10, timed_runs=100):
    """
    Compare PyTorch and TorchScript performance.

    Returns:
        Dictionary with benchmark results
    """
    import torch

    suite = BenchmarkSuite("pytorch_vs_torchscript")
    suite.set_config(warmup_runs=warmup, timed_runs=timed_runs)

    # PyTorch
    pt_fn = create_pytorch_inference_fn(model, device="cpu")
    suite.run_single_benchmark("PyTorch", model, dummy_input, pt_fn)

    # TorchScript
    scripted = torch.jit.trace(model, dummy_input)
    ts_fn = create_pytorch_inference_fn(scripted, device="cpu")
    suite.run_single_benchmark("TorchScript", scripted, dummy_input, ts_fn)

    # Generate report
    print(suite.generate_report())
    print(suite.compare_results("PyTorch"))

    return {"PyTorch": suite.results[0], "TorchScript": suite.results[1]}


def run_comprehensive_benchmark(
    models: Dict[str, Any],
    frameworks: Dict[str, Dict[str, Callable]],
    input_data: Any,
    output_dir: str = "/tmp/blaze_benchmark",
):
    """
    Run a comprehensive benchmark across multiple frameworks and models.

    Args:
        models: Dictionary of model instances
        frameworks: Framework configurations
        input_data: Input data for inference
        output_dir: Directory to save results

    Returns:
        Dictionary mapping (model_name, framework_name) to results
    """
    import os

    os.makedirs(output_dir, exist_ok=True)

    suite = BenchmarkSuite("comprehensive")

    # Run benchmarks for each model
    results = {}

    for model_name, model in models.items():
        print(f"\nBenchmarking {model_name}...")

        for fw_name, fw_config in frameworks.items():
            inference_fn = fw_config["inference_fn"]

            result = suite.run_single_benchmark(fw_name, model, input_data, inference_fn)

            results[(model_name, fw_name)] = result

    # Save results
    suite.save_results(os.path.join(output_dir, "results.csv"))

    # Generate reports
    suite.print_summary()

    return results


def quick_benchmark(model, input_fn, name="Model", warmup=10, runs=100):
    """
    Quick benchmark for a single model and function.

    Args:
        model: The model instance
        input_fn: Function that runs inference
        name: Name for display
        warmup: Number of warmup iterations
        runs: Number of timed iterations

    Returns:
        BenchmarkResult object
    """
    suite = BenchmarkSuite(f"benchmark_{name}")
    suite.set_config(warmup_runs=warmup, timed_runs=runs)

    result = suite.run_single_benchmark(name, model, input_fn, input_fn)

    print(f"\n{name} Results:")
    print(f"  Latency: {result.latency_ms:.3f} ms")
    print(f"  Throughput: {result.throughput_samples_per_sec:.1f} samples/sec")
    print(f"  Memory: {result.memory_mb:.2f} MB")

    return result


if __name__ == "__main__":
    # Example usage
    print("Blaze Benchmark Utilities")
    print("This module provides benchmarking utilities for comparing")
    print("PyTorch, TorchScript, ONNX, and Blaze frameworks.")
    print("\nAvailable functions:")
    print("  - BenchmarkSuite: Comprehensive benchmarking suite")
    print("  - quick_benchmark: Quick single-model benchmark")
    print("  - compare_pytorch_torchscript: Compare PyTorch vs TorchScript")
    print("  - run_comprehensive_benchmark: Multi-framework benchmark")
