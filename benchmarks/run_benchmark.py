import os
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch
from models.cnn import BenchmarkCNN

# Import benchmark models
from models.mlp import BenchmarkMLP
from models.resnet_mini import MiniResNet
from tabulate import tabulate

# Configuration
WARMUP = 50
RUNS = 500
DEVICE = "cpu"
OUTPUT_DIR = "/tmp/blaze_benchmark"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def measure_latency(fn, warmup=WARMUP, runs=RUNS):
    """Measure average latency of a function in milliseconds."""
    for _ in range(warmup):
        fn()

    if DEVICE == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(runs):
        fn()

    if DEVICE == "cuda":
        torch.cuda.synchronize()

    end = time.perf_counter()
    avg_latency = (end - start) / runs * 1000  # Convert to ms
    return avg_latency


def get_file_size_mb(path):
    """Get file size in megabytes."""
    if not os.path.exists(path):
        return 0.0
    return os.path.getsize(path) / (1024 * 1024)


def benchmark_pytorch(model, dummy_input, name):
    """Benchmark PyTorch model."""
    model.eval()
    model.to(DEVICE)

    # Measure latency
    def forward():
        with torch.no_grad():
            _ = model(dummy_input.to(DEVICE))

    latency = measure_latency(forward)

    # Save model and measure size
    pt_path = os.path.join(OUTPUT_DIR, f"{name}_pytorch.pt")
    torch.save(model.state_dict(), pt_path)
    size_mb = get_file_size_mb(pt_path)

    return {
        "PyTorch": {
            "latency_ms": latency,
            "size_mb": size_mb,
        }
    }


def benchmark_torchscript(model, dummy_input, name):
    """Benchmark TorchScript model."""
    model.eval()
    model.to(DEVICE)

    # Trace and compile model
    traced = torch.jit.trace(model, dummy_input)
    traced.to(DEVICE)

    # Measure latency
    def forward():
        with torch.no_grad():
            _ = traced(dummy_input.to(DEVICE))

    latency = measure_latency(forward)

    # Save model and measure size
    ts_path = os.path.join(OUTPUT_DIR, f"{name}_torchscript.pt")
    traced.save(ts_path)
    size_mb = get_file_size_mb(ts_path)

    return {
        "TorchScript": {
            "latency_ms": latency,
            "size_mb": size_mb,
        }
    }


def benchmark_onnx(model, dummy_input, name):
    """Benchmark ONNX model with ONNX Runtime."""
    model.eval()
    model.to(DEVICE)

    # Export to ONNX
    onnx_path = os.path.join(OUTPUT_DIR, f"{name}.onnx")
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        opset_version=17,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch"}},
    )

    # Create ONNX Runtime session
    providers = ["CUDAExecutionProvider"] if DEVICE == "cuda" else ["CPUExecutionProvider"]
    session = ort.InferenceSession(onnx_path, providers=providers)

    # Prepare input
    dummy_input_np = dummy_input.numpy()
    onnx_input = {session.get_inputs()[0].name: dummy_input_np}

    # Measure latency
    def forward():
        _ = session.run(None, onnx_input)

    latency = measure_latency(forward)

    # Measure file size
    size_mb = get_file_size_mb(onnx_path)

    return {
        "ONNX": {
            "latency_ms": latency,
            "size_mb": size_mb,
        }
    }


def benchmark_blaze(model, dummy_input, name, quantize=None):
    """Benchmark Blaze framework."""
    try:
        import blaze
    except ImportError:
        print("Warning: Blaze Python bindings not found. Skipping Blaze benchmarks.")
        print("To install Blaze, run: maturin develop in crates/blaze-py")
        return {}

    model.eval()
    model.to(DEVICE)

    # Export to Blaze format
    blaze_path = os.path.join(OUTPUT_DIR, f"{name}_blaze.blaze")

    try:
        if quantize:
            blaze.export(model, dummy_input, blaze_path, quantize=quantize, compress=True)
            framework_name = f"Blaze-{quantize.upper()}"
        else:
            blaze.export(model, dummy_input, blaze_path, compress=True)
            framework_name = "Blaze"
    except Exception as e:
        print(f"Warning: Failed to export Blaze model: {e}")
        return {}

    # Create Blaze session
    try:
        session = blaze.Session(blaze_path)
    except Exception as e:
        print(f"Warning: Failed to load Blaze session: {e}")
        return {}

    # Prepare input
    dummy_input_np = dummy_input.numpy()

    # Measure latency
    def forward():
        _ = session.run(dummy_input_np)

    latency = measure_latency(forward)

    # Measure file size
    size_mb = get_file_size_mb(blaze_path)

    return {
        framework_name: {
            "latency_ms": latency,
            "size_mb": size_mb,
        }
    }


def benchmark_model(name, model, dummy_input, enable_blaze=True, enable_quantization=False):
    """Run complete benchmark for a single model."""
    print(f"\n{'=' * 60}")
    print(f"  Benchmarking: {name}")
    print(f"{'=' * 60}")
    print(f"  Input shape: {tuple(dummy_input.shape)}")
    print(f"  Number of parameters: {sum(p.numel() for p in model.parameters()):,}")
    print()

    results = {}

    # PyTorch
    print("  Benchmarking PyTorch...")
    pt_result = benchmark_pytorch(model, dummy_input, name)
    results.update(pt_result)
    print(
        f"    ✓ PyTorch: {pt_result['PyTorch']['latency_ms']:.3f} ms, {pt_result['PyTorch']['size_mb']:.2f} MB"
    )

    # TorchScript
    print("  Benchmarking TorchScript...")
    ts_result = benchmark_torchscript(model, dummy_input, name)
    results.update(ts_result)
    print(
        f"    ✓ TorchScript: {ts_result['TorchScript']['latency_ms']:.3f} ms, {ts_result['TorchScript']['size_mb']:.2f} MB"
    )

    # ONNX
    print("  Benchmarking ONNX Runtime...")
    onnx_result = benchmark_onnx(model, dummy_input, name)
    results.update(onnx_result)
    print(
        f"    ✓ ONNX: {onnx_result['ONNX']['latency_ms']:.3f} ms, {onnx_result['ONNX']['size_mb']:.2f} MB"
    )

    # Blaze
    if enable_blaze:
        print("  Benchmarking Blaze...")
        blaze_result = benchmark_blaze(model, dummy_input, name, quantize=None)
        results.update(blaze_result)
        if "Blaze" in blaze_result:
            print(
                f"    ✓ Blaze: {blaze_result['Blaze']['latency_ms']:.3f} ms, {blaze_result['Blaze']['size_mb']:.2f} MB"
            )

        # Blaze with INT8 quantization
        if enable_quantization:
            print("  Benchmarking Blaze (INT8)...")
            blaze_int8_result = benchmark_blaze(model, dummy_input, name, quantize="int8")
            results.update(blaze_int8_result)
            if "Blaze-INT8" in blaze_int8_result:
                print(
                    f"    ✓ Blaze-INT8: {blaze_int8_result['Blaze-INT8']['latency_ms']:.3f} ms, {blaze_int8_result['Blaze-INT8']['size_mb']:.2f} MB"
                )

    # Blaze with FP16 quantization
    if enable_blaze and enable_quantization:
        print("  Benchmarking Blaze (FP16)...")
        blaze_fp16_result = benchmark_blaze(model, dummy_input, name, quantize="fp16")
        results.update(blaze_fp16_result)
        if "Blaze-FP16" in blaze_fp16_result:
            print(
                f"    ✓ Blaze-FP16: {blaze_fp16_result['Blaze-FP16']['latency_ms']:.3f} ms, {blaze_fp16_result['Blaze-FP16']['size_mb']:.2f} MB"
            )

    return results


def print_results(name, results):
    """Print benchmark results in a formatted table."""
    print(f"\n{'=' * 80}")
    print(f"  Results for: {name}")
    print(f"{'=' * 80}")

    # Prepare table data
    rows = []
    for framework, metrics in results.items():
        latency = metrics.get("latency_ms", 0)
        size = metrics.get("size_mb", 0)
        rows.append([framework, f"{latency:.3f}", f"{size:.2f}"])

    # Print table
    print("\n  Latency (ms) | Size (MB)")
    print("  " + "-" * 60)
    for row in rows:
        print(f"  {row[0]:<15} | {row[1]:>15} | {row[2]:>15}")

    # Calculate speedup relative to PyTorch
    if "PyTorch" in results:
        pt_latency = results["PyTorch"]["latency_ms"]
        pt_size = results["PyTorch"]["size_mb"]

        print("\n  Speedup vs PyTorch:")
        print("  " + "-" * 60)
        for framework, metrics in results.items():
            if framework == "PyTorch":
                continue
            latency = metrics.get("latency_ms", 0)
            size = metrics.get("size_mb", 0)

            speedup = pt_latency / latency if latency > 0 else 0
            size_reduction = (1 - size / pt_size) * 100 if pt_size > 0 else 0

            print(
                f"  {framework:<15}: {speedup:>6.2f}x speedup, {size_reduction:>6.1f}% size reduction"
            )


def main():
    """Main benchmark runner."""
    print("\n" + "=" * 80)
    print("  Blaze AI Compiler - Benchmark Suite")
    print("=" * 80)
    print(f"\n  Configuration:")
    print(f"    - Warmup runs: {WARMUP}")
    print(f"    - Timed runs: {RUNS}")
    print(f"    - Device: {DEVICE}")
    print(f"    - Output directory: {OUTPUT_DIR}")

    # Test configurations
    configs = [
        {
            "name": "MLP",
            "model": BenchmarkMLP(),
            "input": torch.randn(1, 784),
        },
        {
            "name": "CNN",
            "model": BenchmarkCNN(),
            "input": torch.randn(1, 3, 224, 224),
        },
        {
            "name": "Mini-ResNet",
            "model": MiniResNet(),
            "input": torch.randn(1, 3, 64, 64),
        },
    ]

    # Run benchmarks
    all_results = {}
    for config in configs:
        results = benchmark_model(
            config["name"],
            config["model"],
            config["input"],
            enable_blaze=True,
            enable_quantization=True,
        )
        all_results[config["name"]] = results
        print_results(config["name"], results)

    # Summary statistics
    print("\n" + "=" * 80)
    print("  Summary Statistics")
    print("=" * 80)

    # Calculate average speedup across all models
    if "Blaze" in all_results.get("MLP", {}):
        frameworks = [k for k in all_results["MLP"].keys() if k != "PyTorch"]
        print("\n  Average speedup across all models:")
        for fw in frameworks:
            avg_speedup = 0.0
            count = 0
            for model_results in all_results.values():
                if fw in model_results and "PyTorch" in model_results:
                    pt_latency = model_results["PyTorch"]["latency_ms"]
                    fw_latency = model_results[fw]["latency_ms"]
                    if fw_latency > 0:
                        avg_speedup += pt_latency / fw_latency
                        count += 1

            if count > 0:
                avg_speedup /= count
                print(f"    {fw:<20}: {avg_speedup:.2f}x")

    print("\n  Benchmark completed successfully!")
    print(f"  Results saved to: {OUTPUT_DIR}")
    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
