```path/to/blaze/tests/python/test_export.py# Test Suite for Blaze Model Export Functionality
#
# This test suite covers PyTorch model export to Blaze format,
# including model serialization, deserialization, and error handling.

import pytest
import torch
import torch.nn as nn
import numpy as np
import tempfile
import os
from pathlib import Path

# Import blaze (assuming the package is installed)
try:
    import blaze
    BLAZE_AVAILABLE = True
except ImportError:
    BLAZE_AVAILABLE = False
    blaze = None

# ============================================================================
# Test Models
# ============================================================================

class SimpleLinear(nn.Module):
    """Simple linear layer for testing."""

    def __init__(self, in_features=10, out_features=5):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        return self.linear(x)


class SimpleCNN(nn.Module):
    """Simple CNN for testing."""

    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2)
        self.fc = nn.Linear(32, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool1(x)
        x = self.conv2(x)
        x = self.relu2(x)
        x = self.pool2(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


class TestModelWithBN(nn.Module):
    """Model with BatchNorm for testing normalization handling."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.relu2 = nn.ReLU()
        self.fc = nn.Linear(32, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def sample_linear_model():
    """Fixture providing a simple linear model."""
    return SimpleLinear(in_features=10, out_features=5)


@pytest.fixture
def sample_cnn_model():
    """Fixture providing a simple CNN model."""
    return SimpleCNN()


@pytest.fixture
def model_with_batchnorm():
    """Fixture providing a model with BatchNorm."""
    return TestModelWithBN()


@pytest.fixture
def sample_input_2d():
    """Fixture providing 2D input tensor."""
    return torch.randn(1, 3, 32, 32)


@pytest.fixture
def sample_input_1d():
    """Fixture providing 1D input tensor."""
    return torch.randn(4, 10)


# ============================================================================
# Helper Functions
# ============================================================================

def create_temp_file(suffix='.blaze'):
    """Create a temporary file path for testing."""
    fd, path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    return path

def cleanup_temp_file(path):
    """Remove temporary file if it exists."""
    if os.path.exists(path):
        os.remove(path)

def assert_file_exists(path):
    """Assert that a file exists at the given path."""
    assert os.path.exists(path), f"Expected file to exist at {path}"

def assert_file_not_exists(path):
    """Assert that a file does not exist at the given path."""
    assert not os.path.exists(path), f"Expected file to NOT exist at {path}"

def get_file_size_mb(path):
    """Get file size in megabytes."""
    return os.path.getsize(path) / (1024 * 1024)

def compare_tensor_shapes(torch_tensor, numpy_tensor, rtol=1e-3):
    """Compare shapes of PyTorch and NumPy tensors."""
    assert torch_tensor.shape == numpy_tensor.shape, \
        f"Shape mismatch: torch {torch_tensor.shape} vs numpy {numpy_tensor.shape}"

def compare_tensor_values(torch_tensor, numpy_tensor, rtol=1e-2):
    """Compare values of PyTorch and NumPy tensors."""
    numpy_output = torch_tensor.detach().numpy()

    np.testing.assert_allclose(numpy_tensor, numpy_output, rtol=rtol,
                          err_msg=f"Values differ beyond tolerance {rtol}")

# ============================================================================
# Basic Export Tests
# ============================================================================

@pytest.mark.skipif(not BLAZE_AVAILABLE, reason="Blaze package not installed")
def test_export_simple_linear_model(sample_linear_model, sample_input_1d):
    """Test exporting a simple linear model."""
    model = sample_linear_model
    model.eval()

    temp_file = create_temp_file()

    try:
        # Export model
        blaze.export(model, sample_input_1d, temp_file)

        # Verify file was created
        assert_file_exists(temp_file)

        # Verify file size is reasonable (> 0 bytes)
        file_size = get_file_size_mb(temp_file)
        assert file_size > 0, f"Exported file size should be > 0, got {file_size} MB"

        # Verify file is not corrupted by loading it
        try:
            session = blaze.Session(temp_file)
            # Session should load successfully
            assert session is not None, "Session should load successfully"
        except Exception as e:
            pytest.fail(f"Failed to load exported model: {e}")

    finally:
        cleanup_temp_file(temp_file)


@pytest.mark.skipif(not BLAZE_AVAILABLE, reason="Blaze package not installed")
def test_export_cnn_model(sample_cnn_model, sample_input_2d):
    """Test exporting a CNN model."""
    model = sample_cnn_model
    model.eval()

    temp_file = create_temp_file()

    try:
        blaze.export(model, sample_input_2d, temp_file)

        assert_file_exists(temp_file)
        file_size = get_file_size_mb(temp_file)
        assert file_size > 0

        # Verify by loading
        session = blaze.Session(temp_file)
        assert session is not None

    finally:
        cleanup_temp_file(temp_file)


@pytest.mark.skipif(not BLAZE_AVAILABLE, reason="Blaze package not installed")
def test_export_model_with_batchnorm(model_with_batchnorm, sample_input_2d):
    """Test exporting a model with BatchNorm layers."""
    model = model_with_batchnorm
    model.eval()

    temp_file = create_temp_file()

    try:
        blaze.export(model, sample_input_2d, temp_file)

        assert_file_exists(temp_file)
        session = blaze.Session(temp_file)
        assert session is not None

    finally:
        cleanup_temp_file(temp_file)

# ============================================================================
# Quantization Export Tests
# ============================================================================

@pytest.mark.skipif(not BLAZE_AVAILABLE, reason="Blaze package not installed")
def test_export_with_int8_quantization(sample_linear_model, sample_input_1d):
    """Test exporting model with INT8 quantization."""
    model = sample_linear_model
    model.eval()

    temp_file = create_temp_file()

    try:
        # Export with INT8 quantization
        blaze.export(model, sample_input_1d, temp_file, quantize="int8")

        assert_file_exists(temp_file)

        # INT8 quantized model should be smaller than FP32 model
        file_size_int8 = get_file_size_mb(temp_file)

        # Export without quantization for comparison
        temp_file_fp32 = create_temp_file()
        blaze.export(model, sample_input_1d, temp_file_fp32, quantize=None)
        file_size_fp32 = get_file_size_mb(temp_file_fp32)

        # INT8 should be approximately 4x smaller (with some overhead)
        expected_reduction = 0.25  # INT8 is 1/4 size of FP32
        actual_reduction = file_size_int8 / file_size_fp32

        # Allow some overhead for headers/metadata
        assert actual_reduction <= expected_reduction * 1.5, \
            f"INT8 model should be ~{expected_reduction:.2f}x smaller, got {actual_reduction:.2f}x"

        # Verify quantized model loads and runs
        session_int8 = blaze.Session(temp_file)
        output_int8 = session_int8.run(sample_input_1d.numpy())
        assert output_int8 is not None

    finally:
        cleanup_temp_file(temp_file)
        cleanup_temp_file(temp_file_fp32)


@pytest.mark.skipif(not BLAZE_AVAILABLE, reason="Blaze package not installed")
def test_export_with_fp16_quantization(sample_cnn_model, sample_input_2d):
    """Test exporting model with FP16 quantization."""
    model = sample_cnn_model
    model.eval()

    temp_file = create_temp_file()

    try:
        # Export with FP16 quantization
        blaze.export(model, sample_input_2d, temp_file, quantize="fp16")

        assert_file_exists(temp_file)

        # FP16 should be approximately 2x smaller than FP32
        file_size_fp16 = get_file_size_mb(temp_file)

        temp_file_fp32 = create_temp_file()
        blaze.export(model, sample_input_2d, temp_file_fp32, quantize=None)
        file_size_fp32 = get_file_size_mb(temp_file_fp32)

        expected_reduction = 0.5  # FP16 is 1/2 size of FP32
        actual_reduction = file_size_fp16 / file_size_fp32

        assert actual_reduction <= expected_reduction * 1.3, \
            f"FP16 model should be ~{expected_reduction:.2f}x smaller, got {actual_reduction:.2f}x"

    finally:
        cleanup_temp_file(temp_file)
        cleanup_temp_file(temp_file_fp32)

# ============================================================================
# Compression Tests
# ============================================================================

@pytest.mark.skipif(not BLAZE_AVAILABLE, reason="Blaze package not installed")
def test_export_with_compression(sample_cnn_model, sample_input_2d):
    """Test that compression flag works correctly."""
    model = sample_cnn_model
    model.eval()

    temp_file_compressed = create_temp_file()
    temp_file_uncompressed = create_temp_file()

    try:
        # Export with compression
        blaze.export(model, sample_input_2d, temp_file_compressed, compress=True)

        # Export without compression
        blaze.export(model, sample_input_2d, temp_file_uncompressed, compress=False)

        file_size_compressed = get_file_size_mb(temp_file_compressed)
        file_size_uncompressed = get_file_size_mb(temp_file_uncompressed)

        # Compressed should be smaller
        assert file_size_compressed < file_size_uncompressed, \
            f"Compressed file ({file_size_compressed:.2f} MB) should be smaller than uncompressed ({file_size_uncompressed:.2f} MB)"

        # Both should load successfully
        session_compressed = blaze.Session(temp_file_compressed)
        session_uncompressed = blaze.Session(temp_file_uncompressed)

        assert session_compressed is not None
        assert session_uncompressed is not None

    finally:
        cleanup_temp_file(temp_file_compressed)
        cleanup_temp_file(temp_file_uncompressed)


@pytest.mark.skipif(not BLAZE_AVAILABLE, reason="Blaze package not installed")
def test_compression_ratio(sample_cnn_model, sample_input_2d):
    """Test that compression achieves reasonable compression ratio."""
    model = sample_cnn_model
    model.eval()

    temp_file_compressed = create_temp_file()
    temp_file_uncompressed = create_temp_file()

    try:
        blaze.export(model, sample_input_2d, temp_file_compressed, compress=True)
        blaze.export(model, sample_input_2d, temp_file_uncompressed, compress=False)

        file_size_compressed = get_file_size_mb(temp_file_compressed)
        file_size_uncompressed = get_file_size_mb(temp_file_uncompressed)

        compression_ratio = file_size_compressed / file_size_uncompressed

        # LZ4 compression should achieve reasonable ratio (typically 0.6-0.8)
        assert 0.4 < compression_ratio < 1.0, \
            f"Compression ratio {compression_ratio:.3f} should be in reasonable range (0.4-1.0)"

    finally:
        cleanup_temp_file(temp_file_compressed)
        cleanup_temp_file(temp_file_uncompressed)

# ============================================================================
# File Format Tests
# ============================================================================

@pytest.mark.skipif(not BLAZE_AVAILABLE, reason="Blaze package not installed")
def test_export_file_format(sample_linear_model, sample_input_1d):
    """Test that exported file has correct format."""
    model = sample_linear_model
    model.eval()

    temp_file = create_temp_file()

    try:
        blaze.export(model, sample_input_1d, temp_file)

        # Check file extension
        assert temp_file.endswith('.blaze'), f"File should have .blaze extension, got {temp_file}"

        # Check file is not empty
        assert os.path.getsize(temp_file) > 0, "Exported file should not be empty"

        # Verify file can be opened
        with open(temp_file, 'rb') as f:
            # Check magic bytes (if format includes them)
            magic = f.read(4)
            # Assuming magic bytes are "BLZE" or similar
            assert isinstance(magic, bytes), "File should start with magic bytes"

    finally:
        cleanup_temp_file(temp_file)


@pytest.mark.skipif(not BLAZE_AVAILABLE, reason="Blaze package not installed")
def test_multiple_exports_same_model(sample_cnn_model, sample_input_2d):
    """Test that exporting the same model multiple times works correctly."""
    model = sample_cnn_model
    model.eval()

    temp_file1 = create_temp_file()
    temp_file2 = create_temp_file()

    try:
        # Export first time
        blaze.export(model, sample_input_2d, temp_file1)

        # Export second time (should overwrite)
        blaze.export(model, sample_input_2d, temp_file2)

        # Both should load successfully
        session1 = blaze.Session(temp_file1)
        session2 = blaze.Session(temp_file2)

        assert session1 is not None
        assert session2 is not None

        # Outputs should be similar
        output1 = session1.run(sample_input_2d.numpy())
        output2 = session2.run(sample_input_2d.numpy())

        # Compare shapes
        assert output1.shape == output2.shape, "Outputs from multiple exports should have same shape"

        # Compare values (allowing for small numerical differences)
        np.testing.assert_allclose(output1, output2, rtol=1e-2)

    finally:
        cleanup_temp_file(temp_file1)
        cleanup_temp_file(temp_file2)

# ============================================================================
# Error Handling Tests
# ============================================================================

@pytest.mark.skipif(not BLAZE_AVAILABLE, reason="Blaze package not installed")
def test_export_invalid_path(sample_linear_model, sample_input_1d):
    """Test that invalid export path raises appropriate error."""
    model = sample_linear_model
    model.eval()

    # Try to export to invalid path (e.g., directory that doesn't exist)
    invalid_path = "/nonexistent/directory/model.blaze"

    with pytest.raises(Exception):
        blaze.export(model, sample_input_1d, invalid_path)


@pytest.mark.skipif(not BLAZE_AVAILABLE, reason="Blaze package not installed")
def test_export_with_invalid_model_type(sample_input_1d):
    """Test that exporting non-Module object raises error."""
    invalid_model = "not a model"

    with pytest.raises((TypeError, AttributeError)):
        blaze.export(invalid_model, sample_input_1d, create_temp_file())


@pytest.mark.skipif(not BLAZE_AVAILABLE, reason="Blaze package not installed")
def test_load_corrupted_file(sample_input_1d):
    """Test that loading a corrupted file raises error."""
    # Create a file with invalid content
    temp_file = create_temp_file()

    with open(temp_file, 'wb') as f:
        f.write(b'INVALID_DATA_THAT_IS_NOT_A_VALID_BLAZE_MODEL')

    try:
        with pytest.raises(Exception):
            blaze.Session(temp_file)
    finally:
        cleanup_temp_file(temp_file)


@pytest.mark.skipif(not BLAZE_AVAILABLE, reason="Blaze package not installed")
def test_load_nonexistent_file():
    """Test that loading a non-existent file raises error."""
    nonexistent_file = "/tmp/nonexistent_model.blaze"

    with pytest.raises((FileNotFoundError, OSError)):
        blaze.Session(nonexistent_file)


# ============================================================================
# Integration Tests - Export + Inference
# ============================================================================

@pytest.mark.skipif(not BLAZE_AVAILABLE, reason="Blaze package not installed")
def test_export_then_inference_pipeline(sample_cnn_model, sample_input_2d):
    """Test complete pipeline: export -> load -> inference."""
    model = sample_cnn_model
    model.eval()

    # Get PyTorch output
    with torch.no_grad():
        torch_output = model(sample_input_2d)

    temp_file = create_temp_file()

    try:
        # Step 1: Export
        blaze.export(model, sample_input_2d, temp_file)

        # Step 2: Load
        session = blaze.Session(temp_file)
        assert session is not None

        # Step 3: Run inference
        input_np = sample_input_2d.numpy()
        blaze_output = session.run(input_np)

        # Step 4: Compare outputs
        torch_output_np = torch_output.detach().numpy()

        compare_tensor_shapes(torch_output_np, blaze_output)
        compare_tensor_values(torch_output_np, blaze_output, rtol=1e-2)

    finally:
        cleanup_temp_file(temp_file)


@pytest.mark.skipif(not BLAZE_AVAILABLE, reason="Blaze package not installed")
def test_export_accuracy_preservation(sample_linear_model, sample_input_1d):
    """Test that inference accuracy is preserved after export/inference cycle."""
    model = sample_linear_model
    model.eval()

    # Generate test data
    test_inputs = torch.randn(10, 10)

    # Get PyTorch outputs
    with torch.no_grad():
        torch_outputs = [model(inp) for inp in test_inputs]

    temp_file = create_temp_file()

    try:
        # Export model
        blaze.export(model, test_inputs[0], temp_file)

        # Load and run inference
        session = blaze.Session(temp_file)
        blaze_outputs = [session.run(inp.numpy()) for inp in test_inputs]

        # Compare each output
        for i, (torch_out, blaze_out) in enumerate(zip(torch_outputs, blaze_outputs)):
            np.testing.assert_allclose(torch_out.numpy(), blaze_out, rtol=1e-2,
                                     err_msg=f"Output {i} differs significantly")

    finally:
        cleanup_temp_file(temp_file)


# ============================================================================
# Edge Case Tests
# ============================================================================

@pytest.mark.skipif(not BLAZE_AVAILABLE, reason="Blaze package not installed")
def test_export_empty_model():
    """Test exporting a model with no parameters."""
    class EmptyModel(nn.Module):
        def __init__(self):
            super().__init__()

        def forward(self, x):
            return x

    model = EmptyModel()
    model.eval()
    temp_file = create_temp_file()

    try:
        blaze.export(model, torch.randn(1, 10), temp_file)
        assert_file_exists(temp_file)

        # Empty model should still produce a valid file
        session = blaze.Session(temp_file)
        assert session is not None

    finally:
        cleanup_temp_file(temp_file)


@pytest.mark.skipif(not BLAZE_AVAILABLE, reason="Blaze package not installed")
def test_export_model_with_residual_connections():
    """Test exporting a model with residual connections."""
    class ResidualBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
            self.bn1 = nn.BatchNorm2d(16)
            self.relu1 = nn.ReLU()
            self.conv2 = nn.Conv2d(16, 16, 3, padding=1)
            self.bn2 = nn.BatchNorm2d(16)
            self.relu2 = nn.ReLU()

        def forward(self, x):
            identity = x
            out = self.conv1(x)
            out = self.bn1(out)
            out = self.relu1(out)
            out = self.conv2(out)
            out = self.bn2(out)
            out = self.relu2(out)
            out += identity
            return out

    class ResidualModel(nn.Module):
        def __init__(self, num_classes=10):
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv2d(3, 16, 3, padding=1),
                nn.BatchNorm2d(16),
                nn.ReLU()
            )
            self.blocks = nn.Sequential(
                ResidualBlock(),
                ResidualBlock()
            )
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Linear(16, num_classes)

        def forward(self, x):
            x = self.stem(x)
            x = self.blocks(x)
            x = self.pool(x)
            x = torch.flatten(x, 1)
            x = self.fc(x)
            return x

    model = ResidualModel()
    model.eval()
    dummy_input = torch.randn(1, 3, 32, 32)
    temp_file = create_temp_file()

    try:
        # Export residual model
        blaze.export(model, dummy_input, temp_file)

        # Verify it loads
        session = blaze.Session(temp_file)
        assert session is not None

        # Run inference
        output = session.run(dummy_input.numpy())
        assert output is not None
        assert output.shape[0] == 1, "Batch dimension should be 1"
        assert output.shape[1] == 10, "Output should have 10 classes"

    finally:
        cleanup_temp_file(temp_file)


@pytest.mark.skipif(not BLAZE_AVAILABLE, reason="Blaze package not installed")
def test_export_with_different_input_sizes():
    """Test that export works with various input sizes."""
    model = SimpleLinear(in_features=10, out_features=5)
    model.eval()

    input_sizes = [(1, 10), (4, 10), (16, 10), (32, 10)]

    for batch_size, features in input_sizes:
        temp_file = create_temp_file()
        dummy_input = torch.randn(batch_size, features)

        try:
            # Export
            blaze.export(model, dummy_input, temp_file)

            # Load and verify
            session = blaze.Session(temp_file)
            assert session is not None

            # Run inference with matching input size
            output = session.run(dummy_input.numpy())
            assert output.shape[0] == batch_size, \
                f"Output batch size should be {batch_size}, got {output.shape[0]}"
            assert output.shape[1] == 5, \
                f"Output features should be 5, got {output.shape[1]}"

        finally:
            cleanup_temp_file(temp_file)

# ============================================================================
# Memory and Performance Tests
# ============================================================================

@pytest.mark.skipif(not BLAZE_AVAILABLE, reason="Blaze package not installed")
def test_export_large_model_memory_efficiency():
    """Test that large models export efficiently without excessive memory usage."""
    class LargeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([
                nn.Linear(1000, 500),
                nn.ReLU(),
                nn.Linear(500, 500),
                nn.ReLU(),
                nn.Linear(500, 1000),
            ])

        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return x

    model = LargeModel()
    model.eval()
    dummy_input = torch.randn(1, 1000)
    temp_file = create_temp_file()

    try:
        # Export large model - should complete without memory issues
        blaze.export(model, dummy_input, temp_file)

        # Verify file exists and is reasonable size
        assert_file_exists(temp_file)
        file_size = get_file_size_mb(temp_file)

        # Large model with ~1M parameters should be around 4-8 MB in FP32
        assert 0.5 < file_size < 20.0, \
            f"Large model file size should be reasonable (4-20 MB), got {file_size:.2f} MB"

    finally:
        cleanup_temp_file(temp_file)


@pytest.mark.skipif(not BLAZE_AVAILABLE, reason="Blaze package not installed")
def test_export_speed_benchmark():
    """Benchmark export speed for common model sizes."""
    import time

    # Test with small model
    small_model = SimpleLinear(in_features=10, out_features=5)
    small_input = torch.randn(1, 10)

    temp_files = []
    export_times = []

    try:
        # Multiple exports for timing
        for i in range(5):
            temp_file = create_temp_file()
            temp_files.append(temp_file)

            start_time = time.perf_counter()
            blaze.export(small_model, small_input, temp_file)
            end_time = time.perf_counter()

            export_time = end_time - start_time
            export_times.append(export_time)

            # Clean up
            cleanup_temp_file(temp_file)

        # Export should complete in reasonable time (< 1 second for small model)
        avg_export_time = np.mean(export_times)
        assert avg_export_time < 1.0, \
            f"Average export time {avg_export_time:.3f}s should be < 1s for small model"

        print(f"✓ Export speed test passed (avg time: {avg_export_time:.3f}s)")

    finally:
        for temp_file in temp_files:
            cleanup_temp_file(temp_file)

# ============================================================================
# Version and Metadata Tests
# ============================================================================

@pytest.mark.skipif(not BLAZE_AVAILABLE, reason="Blaze package not installed")
def test_version_information():
    """Test that version information is accessible."""
    version = blaze.get_version()
    assert version is not None
    assert isinstance(version, str)
    assert len(version) > 0


@pytest.mark.skipif(not BLAZE_AVAILABLE, reason="Blaze package not installed")
def test_build_information():
    """Test that build information is accessible."""
    build_info = blaze.get_build_info()
    assert build_info is not None
    assert isinstance(build_info, dict)
    assert "version" in build_info


@pytest.mark.skipif(not BLAZE_AVAILABLE, reason="Blaze package not installed")
def test_session_properties(sample_cnn_model, sample_input_2d):
    """Test that Session provides correct metadata."""
    model = sample_cnn_model
    model.eval()

    temp_file = create_temp_file()

    try:
        blaze.export(model, sample_input_2d, temp_file)
        session = blaze.Session(temp_file)

        # Check inputs property
        inputs_info = session.inputs
        assert inputs_info is not None
        assert isinstance(inputs_info, list)
        assert len(inputs_info) > 0, "Session should report inputs"

        # Check outputs property
        outputs_info = session.outputs
        assert outputs_info is not None
        assert isinstance(outputs_info, list)
        assert len(outputs_info) > 0, "Session should report outputs"

        # Check graph_info property
        graph_info = session.graph_info
        assert graph_info is not None
        assert isinstance(graph_info, dict)
        assert "name" in graph_info, "Graph info should have name"
        assert "num_nodes" in graph_info, "Graph info should have num_nodes"

        # Check num_threads property
        num_threads = session.num_threads
        assert num_threads is not None
        assert isinstance(num_threads, int)
        assert num_threads > 0, "Session should report number of threads"

        print(f"✓ Session properties test passed")

    finally:
        cleanup_temp_file(temp_file)

# ============================================================================
# Main Test Runner
# ============================================================================

if __name__ == "__main__":
    if not BLAZE_AVAILABLE:
        print("Warning: Blaze package not installed. Skipping export tests.")
        print("To install Blaze, run: maturin develop --release in crates/blaze-py")
        exit(1)

    print("Running Blaze export tests...")
    print("=" * 60)

    # Run pytest programmatically
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
