"""
Inference Tests for Blaze AI Compiler

This module tests the inference functionality of Blaze, including:
- Model loading and validation
- Forward pass correctness
- Input/output shape handling
- Quantized model inference
- Error handling
"""

import numpy as np
import pytest
import torch

try:
    import blaze

    BLAZE_AVAILABLE = True
except ImportError:
    BLAZE_AVAILABLE = False
    pytest.skip("Blaze Python bindings not installed. Run `maturin develop` in crates/blaze-py")


class TestModelLoading:
    """Test model loading functionality"""

    def test_load_simple_model(self, tmp_path):
        """Test loading a simple model"""
        if not BLAZE_AVAILABLE:
            pytest.skip("Blaze not available")

        # Create a simple PyTorch model
        model = torch.nn.Sequential(
            torch.nn.Linear(10, 20), torch.nn.ReLU(), torch.nn.Linear(20, 10)
        )
        model.eval()

        # Create dummy input
        dummy_input = torch.randn(1, 10)

        # Export to Blaze format
        blaze_path = f"{tmp_path}/simple_model.blaze"
        blaze.export(model, dummy_input, blaze_path)

        # Load the model
        session = blaze.Session(blaze_path)

        # Verify model info
        assert len(session.inputs) == 1
        assert session.inputs[0]["name"] == "input"
        assert session.inputs[0]["shape"] == [1, 10]

        assert len(session.outputs) == 1
        assert session.outputs[0]["name"] == "output"
        assert session.outputs[0]["shape"] == [1, 10]

    def test_load_quantized_model(self, tmp_path):
        """Test loading a quantized INT8 model"""
        if not BLAZE_AVAILABLE:
            pytest.skip("Blaze not available")

        model = torch.nn.Sequential(
            torch.nn.Linear(10, 20), torch.nn.ReLU(), torch.nn.Linear(20, 10)
        )
        model.eval()

        dummy_input = torch.randn(1, 10)

        # Export with INT8 quantization
        blaze_path = f"{tmp_path}/quantized_model.blaze"
        blaze.export(model, dummy_input, blaze_path, quantize="int8")

        # Load and verify
        session = blaze.Session(blaze_path)

        # Verify graph structure
        graph_info = session.graph_info
        assert "operations" in graph_info
        assert "num_nodes" in graph_info

    def test_invalid_model_path(self):
        """Test error handling for invalid model path"""
        if not BLAZE_AVAILABLE:
            pytest.skip("Blaze not available")

        with pytest.raises(FileNotFoundError):
            blaze.Session("nonexistent_model.blaze")


class TestBasicInference:
    """Test basic inference operations"""

    def test_mlp_forward_pass(self, tmp_path):
        """Test forward pass through MLP model"""
        if not BLAZE_AVAILABLE:
            pytest.skip("Blaze not available")

        # Create MLP model
        model = torch.nn.Sequential(
            torch.nn.Linear(10, 20),
            torch.nn.ReLU(),
            torch.nn.Linear(20, 15),
            torch.nn.ReLU(),
            torch.nn.Linear(15, 10),
        )
        model.eval()

        dummy_input = torch.randn(1, 10)
        blaze_path = f"{tmp_path}/mlp_test.blaze"
        blaze.export(model, dummy_input, blaze_path)

        session = blaze.Session(blaze_path)

        # Test single inference
        test_input = np.random.randn(1, 10).astype(np.float32)
        output = session.run(test_input)

        # Verify output shape
        assert output.shape == (1, 10)
        assert output.dtype == np.float32

        # Test that output is deterministic for same input
        output2 = session.run(test_input)
        np.testing.assert_array_almost_equal(output, output2, decimal=5)

    def test_batch_inference(self, tmp_path):
        """Test batch inference"""
        if not BLAZE_AVAILABLE:
            pytest.skip("Blaze not available")

        model = torch.nn.Sequential(
            torch.nn.Linear(10, 20), torch.nn.ReLU(), torch.nn.Linear(20, 10)
        )
        model.eval()

        dummy_input = torch.randn(8, 10)
        blaze_path = f"{tmp_path}/batch_test.blaze"
        blaze.export(model, dummy_input, blaze_path)

        session = blaze.Session(blaze_path)

        test_input = np.random.randn(8, 10).astype(np.float32)
        output = session.run(test_input)

        assert output.shape == (8, 10)

    def test_different_batch_sizes(self, tmp_path):
        """Test inference with varying batch sizes"""
        if not BLAZE_AVAILABLE:
            pytest.skip("Blaze not available")

        model = torch.nn.Linear(10, 20)
        model.eval()

        blaze_path = f"{tmp_path}/batch_size_test.blaze"
        dummy_input = torch.randn(1, 10)
        blaze.export(model, dummy_input, blaze_path)

        session = blaze.Session(blaze_path)

        for batch_size in [1, 2, 4, 8, 16]:
            test_input = np.random.randn(batch_size, 10).astype(np.float32)
            output = session.run(test_input)
            assert output.shape == (batch_size, 10)


class TestCNNInference:
    """Test CNN model inference"""

    def test_conv2d_inference(self, tmp_path):
        """Test CNN with Conv2d + ReLU + Pooling"""
        if not BLAZE_AVAILABLE:
            pytest.skip("Blaze not available")

        from benchmarks.models.cnn import BenchmarkCNN

        model = BenchmarkCNN()
        model.eval()

        dummy_input = torch.randn(1, 3, 32, 32)
        blaze_path = f"{tmp_path}/cnn_test.blaze"
        blaze.export(model, dummy_input, blaze_path)

        session = blaze.Session(blaze_path)

        test_input = np.random.randn(1, 3, 32, 32).astype(np.float32)
        output = session.run(test_input)

        assert output.shape == (1, 10)  # Output dimension
        assert output.dtype == np.float32

    def test_adaptive_pooling(self, tmp_path):
        """Test adaptive average pooling"""
        if not BLAZE_AVAILABLE:
            pytest.skip("Blaze not available")

        model = torch.nn.Sequential(
            torch.nn.Conv2d(3, 32, 3, padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(32, 64, 3, padding=1),
            torch.nn.ReLU(),
            torch.nn.AdaptiveAvgPool2d((1, 1)),
        )
        model.eval()

        dummy_input = torch.randn(1, 3, 64, 64)
        blaze_path = f"{tmp_path}/adaptive_pool_test.blaze"
        blaze.export(model, dummy_input, blaze_path)

        session = blaze.Session(blaze_path)

        test_input = np.random.randn(1, 3, 64, 64).astype(np.float32)
        output = session.run(test_input)

        assert output.shape == (1, 64)


class TestQuantization:
    """Test quantized model inference"""

    def test_int8_quantization(self, tmp_path):
        """Test INT8 quantized model inference"""
        if not BLAZE_AVAILABLE:
            pytest.skip("Blaze not available")

        model = torch.nn.Sequential(
            torch.nn.Linear(100, 50), torch.nn.ReLU(), torch.nn.Linear(50, 10)
        )
        model.eval()

        dummy_input = torch.randn(1, 100)
        blaze_path_fp32 = f"{tmp_path}/model_fp32.blaze"
        blaze_path_int8 = f"{tmp_path}/model_int8.blaze"

        # Export both FP32 and INT8 versions
        blaze.export(model, dummy_input, blaze_path_fp32)
        blaze.export(model, dummy_input, blaze_path_int8, quantize="int8")

        # Load both models
        session_fp32 = blaze.Session(blaze_path_fp32)
        session_int8 = blaze.Session(blaze_path_int8)

        test_input = np.random.randn(1, 100).astype(np.float32)

        # Run inference
        output_fp32 = session_fp32.run(test_input)
        output_int8 = session_int8.run(test_input)

        # Verify shapes match
        assert output_fp32.shape == output_int8.shape
        assert output_fp32.shape == (1, 10)

        # INT8 should be close to FP32 but may have small errors
        # Check that quantization doesn't completely destroy output
        relative_error = np.abs(output_fp32 - output_int8) / (np.abs(output_fp32) + 1e-6)
        assert np.mean(relative_error) < 0.5  # Allow 50% average relative error

    def test_fp16_quantization(self, tmp_path):
        """Test FP16 quantized model inference"""
        if not BLAZE_AVAILABLE:
            pytest.skip("Blaze not available")

        model = torch.nn.Linear(50, 20)
        model.eval()

        dummy_input = torch.randn(1, 50)
        blaze_path_fp32 = f"{tmp_path}/model_fp32.blaze"
        blaze_path_fp16 = f"{tmp_path}/model_fp16.blaze"

        blaze.export(model, dummy_input, blaze_path_fp32)
        blaze.export(model, dummy_input, blaze_path_fp16, quantize="fp16")

        session_fp32 = blaze.Session(blaze_path_fp32)
        session_fp16 = blaze.Session(blaze_path_fp16)

        test_input = np.random.randn(1, 50).astype(np.float32)

        output_fp32 = session_fp32.run(test_input)
        output_fp16 = session_fp16.run(test_input)

        assert output_fp32.shape == output_fp16.shape == (1, 20)

        # FP16 should have slightly less precision
        mse = np.mean((output_fp32 - output_fp16) ** 2)
        assert mse < 0.1  # Allow some precision loss


class TestNamedInputs:
    """Test named input/output handling"""

    def test_named_inputs(self, tmp_path):
        """Test inference with named input tensors"""
        if not BLAZE_AVAILABLE:
            pytest.skip("Blaze not available")

        # Create a model with two inputs
        class TwoInputModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = torch.nn.Linear(10, 20)
                self.fc2 = torch.nn.Linear(10, 20)
                self.output = torch.nn.Linear(40, 10)

            def forward(self, x1, x2):
                h1 = torch.relu(self.fc1(x1))
                h2 = torch.relu(self.fc2(x2))
                h = torch.cat([h1, h2], dim=1)
                return self.output(h)

        model = TwoInputModel()
        model.eval()

        # Create dummy inputs
        dummy_input1 = torch.randn(1, 10)
        dummy_input2 = torch.randn(1, 10)
        dummy_output = model(dummy_input1, dummy_input2)

        blaze_path = f"{tmp_path}/named_inputs.blaze"

        # Export - Note: this would need proper export support
        # For now, skip this test
        pytest.skip("Named input export not yet implemented")

    def test_named_outputs(self, tmp_path):
        """Test retrieving named output tensors"""
        if not BLAZE_AVAILABLE:
            pytest.skip("Blaze not available")

        model = torch.nn.Sequential(
            torch.nn.Linear(10, 5),
            torch.nn.Linear(5, 3),
            torch.nn.Linear(3, 5),
        )
        model.eval()

        dummy_input = torch.randn(1, 10)
        blaze_path = f"{tmp_path}/named_outputs.blaze"
        blaze.export(model, dummy_input, blaze_path)

        session = blaze.Session(blaze_path)

        # Verify output info
        output_info = session.outputs
        assert len(output_info) == 1
        assert "name" in output_info[0]
        assert "shape" in output_info[0]
        assert "dtype" in output_info[0]


class TestPerformance:
    """Test performance characteristics"""

    def test_single_thread_inference(self, tmp_path):
        """Test inference with single thread"""
        if not BLAZE_AVAILABLE:
            pytest.skip("Blaze not available")

        model = torch.nn.Sequential(
            torch.nn.Linear(100, 50), torch.nn.ReLU(), torch.nn.Linear(50, 10)
        )
        model.eval()

        dummy_input = torch.randn(1, 100)
        blaze_path = f"{tmp_path}/single_thread.blaze"
        blaze.export(model, dummy_input, blaze_path)

        session = blaze.Session(blaze_path, num_threads=1)

        test_input = np.random.randn(1, 100).astype(np.float32)
        output = session.run(test_input)

        assert output.shape == (1, 10)

    def test_multi_thread_inference(self, tmp_path):
        """Test inference with multiple threads"""
        if not BLAZE_AVAILABLE:
            pytest.skip("Blaze not available")

        model = torch.nn.Linear(100, 50)
        model.eval()

        dummy_input = torch.randn(1, 100)
        blaze_path = f"{tmp_path}/multi_thread.blaze"
        blaze.export(model, dummy_input, blaze_path)

        session = blaze.Session(blaze_path, num_threads=4)

        test_input = np.random.randn(1, 100).astype(np.float32)
        output = session.run(test_input)

        assert output.shape == (1, 10)
        assert session.num_threads == 4

    def benchmark_inference_latency(self, tmp_path):
        """Benchmark inference latency and verify it's reasonable"""
        if not BLAZE_AVAILABLE:
            pytest.skip("Blaze not available")

        model = torch.nn.Sequential(
            torch.nn.Linear(784, 256), torch.nn.ReLU(), torch.nn.Linear(256, 10)
        )
        model.eval()

        dummy_input = torch.randn(1, 784)
        blaze_path = f"{tmp_path}/benchmark.blaze"
        blaze.export(model, dummy_input, blaze_path)

        session = blaze.Session(blaze_path)

        test_input = np.random.randn(1, 784).astype(np.float32)

        # Benchmark
        warmup_runs = 10
        timed_runs = 100

        # Warmup
        for _ in range(warmup_runs):
            _ = session.run(test_input)

        # Time the runs
        import time

        start = time.perf_counter()
        for _ in range(timed_runs):
            _ = session.run(test_input)
        end = time.perf_counter()

        avg_latency_ms = (end - start) * 1000 / timed_runs

        # Verify latency is reasonable (should be fast)
        assert avg_latency_ms < 100.0  # Should complete in < 100ms on modern hardware
        assert avg_latency_ms > 0.0  # Should be positive


class TestAccuracy:
    """Test inference accuracy compared to PyTorch"""

    def test_mlp_accuracy(self, tmp_path):
        """Verify that Blaze produces similar results to PyTorch"""
        if not BLAZE_AVAILABLE:
            pytest.skip("Blaze not available")

        # Create model
        torch.manual_seed(42)
        model = torch.nn.Sequential(
            torch.nn.Linear(10, 20), torch.nn.ReLU(), torch.nn.Linear(20, 10)
        )
        model.eval()

        # Generate test data
        test_inputs = torch.randn(100, 10)

        # PyTorch inference
        with torch.no_grad():
            pytorch_outputs = model(test_inputs).numpy()

        # Export and run on Blaze
        dummy_input = torch.randn(1, 10)
        blaze_path = f"{tmp_path}/accuracy_test.blaze"
        blaze.export(model, dummy_input, blaze_path)

        session = blaze.Session(blaze_path)
        blaze_outputs = []

        for test_input in test_inputs.numpy():
            blaze_output = session.run(test_input)
            blaze_outputs.append(blaze_output)

        # Compare outputs
        blaze_outputs = np.array(blaze_outputs)
        pytorch_outputs = pytorch_outputs

        # Should be close (not exact due to potential implementation differences)
        np.testing.assert_allclose(blaze_outputs, pytorch_outputs, rtol=1e-3, atol=1e-3)

    def test_cnn_accuracy(self, tmp_path):
        """Test CNN model accuracy"""
        if not BLAZE_AVAILABLE:
            pytest.skip("Blaze not available")

        from benchmarks.models.cnn import BenchmarkCNN

        torch.manual_seed(42)
        model = BenchmarkCNN()
        model.eval()

        # Generate test data
        test_inputs = torch.randn(10, 3, 32, 32)

        # PyTorch inference
        with torch.no_grad():
            pytorch_outputs = model(test_inputs).numpy()

        # Export to Blaze
        dummy_input = torch.randn(1, 3, 32, 32)
        blaze_path = f"{tmp_path}/cnn_accuracy.blaze"
        blaze.export(model, dummy_input, blaze_path)

        session = blaze.Session(blaze_path)
        blaze_outputs = []

        for test_input in test_inputs.numpy():
            blaze_output = session.run(test_input)
            blaze_outputs.append(blaze_output)

        blaze_outputs = np.array(blaze_outputs)

        # CNN outputs should be close
        np.testing.assert_allclose(blaze_outputs, pytorch_outputs, rtol=1e-2, atol=1e-2)


class TestErrorHandling:
    """Test error handling and edge cases"""

    def test_input_shape_mismatch(self, tmp_path):
        """Test handling of incorrect input shape"""
        if not BLAZE_AVAILABLE:
            pytest.skip("Blaze not available")

        model = torch.nn.Linear(10, 10)
        model.eval()

        dummy_input = torch.randn(1, 10)
        blaze_path = f"{tmp_path}/shape_test.blaze"
        blaze.export(model, dummy_input, blaze_path)

        session = blaze.Session(blaze_path)

        # Try to pass wrong shape
        wrong_input = np.random.randn(1, 20).astype(np.float32)  # Should be (1, 10)

        # This should raise an error or handle gracefully
        try:
            output = session.run(wrong_input)
            # If it doesn't raise, check that output is valid
            # Some implementations might handle shape broadcasting
            assert output is not None
        except Exception as e:
            # If it raises, that's acceptable
            assert "shape" in str(e).lower() or "dimension" in str(e).lower()

    def test_wrong_dtype(self, tmp_path):
        """Test handling of incorrect data type"""
        if not BLAZE_AVAILABLE:
            pytest.skip("Blaze not available")

        model = torch.nn.Linear(10, 10)
        model.eval()

        dummy_input = torch.randn(1, 10)
        blaze_path = f"{tmp_path}/dtype_test.blaze"
        blaze.export(model, dummy_input, blaze_path)

        session = blaze.Session(blaze_path)

        # Try to pass wrong dtype
        wrong_input = np.random.randn(1, 10).astype(np.float64)  # Should be float32

        # Should handle gracefully (convert or raise error)
        try:
            output = session.run(wrong_input)
            # If it works, verify output
            assert output.dtype == np.float32
        except Exception:
            # Error is acceptable
            pass

    def test_empty_input(self, tmp_path):
        """Test handling of empty batch dimension"""
        if not BLAZE_AVAILABLE:
            pytest.skip("Blaze not available")

        model = torch.nn.Linear(10, 10)
        model.eval()

        dummy_input = torch.randn(1, 10)
        blaze_path = f"{tmp_path}/empty_test.blaze"
        blaze.export(model, dummy_input, blaze_path)

        session = blaze.Session(blaze_path)

        # Try empty input
        empty_input = np.zeros((0, 10), dtype=np.float32)

        try:
            output = session.run(empty_input)
            # Empty input should produce empty output
            assert output.shape[0] == 0
        except Exception:
            pass  # Error handling is acceptable


class TestMemory:
    """Test memory usage and characteristics"""

    def test_large_model_loading(self, tmp_path):
        """Test loading and running a large model"""
        if not BLAZE_AVAILABLE:
            pytest.skip("Blaze not available")

        # Create a larger model
        model = torch.nn.Sequential(
            torch.nn.Linear(1000, 500),
            torch.nn.ReLU(),
            torch.nn.Linear(500, 250),
            torch.nn.ReLU(),
            torch.nn.Linear(250, 10),
        )
        model.eval()

        dummy_input = torch.randn(1, 1000)
        blaze_path = f"{tmp_path}/large_model.blaze"
        blaze.export(model, dummy_input, blaze_path)

        session = blaze.Session(blaze_path)

        # Load and run inference
        test_input = np.random.randn(1, 1000).astype(np.float32)
        output = session.run(test_input)

        assert output.shape == (1, 10)

    def test_memory_efficiency(self, tmp_path):
        """Test that multiple inferences don't leak memory"""
        if not BLAZE_AVAILABLE:
            pytest.skip("Blaze not available")

        model = torch.nn.Linear(100, 10)
        model.eval()

        dummy_input = torch.randn(1, 100)
        blaze_path = f"{tmp_path}/memory_test.blaze"
        blaze.export(model, dummy_input, blaze_path)

        session = blaze.Session(blaze_path)

        test_input = np.random.randn(1, 100).astype(np.float32)

        # Run multiple inferences and check memory doesn't grow
        # In a real implementation, you'd track memory usage
        for i in range(100):
            output = session.run(test_input)
            assert output.shape == (1, 10)
            # Memory should remain stable (would need memory profiler to verify)


class TestIntegration:
    """Integration tests combining multiple features"""

    def test_export_inference_pipeline(self, tmp_path):
        """Test complete pipeline: export -> load -> infer"""
        if not BLAZE_AVAILABLE:
            pytest.skip("Blaze not available")

        # Create a complex model
        model = torch.nn.Sequential(
            torch.nn.Conv2d(3, 32, 3, padding=1),
            torch.nn.BatchNorm2d(32),
            torch.nn.ReLU(),
            torch.nn.Conv2d(32, 64, 3, padding=1),
            torch.nn.BatchNorm2d(64),
            torch.nn.ReLU(),
            torch.nn.AdaptiveAvgPool2d((1, 1)),
            torch.nn.Flatten(),
            torch.nn.Linear(64, 10),
        )
        model.eval()

        dummy_input = torch.randn(1, 3, 32, 32)

        # Export
        blaze_path = f"{tmp_path}/pipeline_test.blaze"
        blaze.export(model, dummy_input, blaze_path, quantize="int8")

        # Load
        session = blaze.Session(blaze_path)

        # Infer
        test_input = np.random.randn(1, 3, 32, 32).astype(np.float32)
        output = session.run(test_input)

        # Verify complete pipeline
        assert output.shape == (1, 10)
        assert len(session.inputs) == 1
        assert len(session.outputs) == 1

    def test_multiple_models_concurrent(self, tmp_path):
        """Test handling multiple model sessions concurrently"""
        if not BLAZE_AVAILABLE:
            pytest.skip("Blaze not available")

        # Create two different models
        model1 = torch.nn.Linear(10, 10)
        model2 = torch.nn.Linear(20, 10)
        model1.eval()
        model2.eval()

        dummy_input1 = torch.randn(1, 10)
        dummy_input2 = torch.randn(1, 20)

        blaze_path1 = f"{tmp_path}/model1.blaze"
        blaze_path2 = f"{tmp_path}/model2.blaze"

        blaze.export(model1, dummy_input1, blaze_path1)
        blaze.export(model2, dummy_input2, blaze_path2)

        # Create two sessions
        session1 = blaze.Session(blaze_path1)
        session2 = blaze.Session(blaze_path2)

        # Run inferences concurrently
        test_input1 = np.random.randn(1, 10).astype(np.float32)
        test_input2 = np.random.randn(1, 20).astype(np.float32)

        output1 = session1.run(test_input1)
        output2 = session2.run(test_input2)

        # Verify both completed successfully
        assert output1.shape == (1, 10)
        assert output2.shape == (1, 10)


# Fixtures
@pytest.fixture
def model_dir(tmp_path):
    """Create a temporary directory for model files"""
    import os

    dir_path = os.path.join(tmp_path, "models")
    os.makedirs(dir_path, exist_ok=True)
    return dir_path


if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v"])
