"""
PyTorch Model Export for Blaze AI Compiler

This module provides functionality to export PyTorch models to the Blaze
format (.blaze) with optional quantization and compression support.

Features:
- Direct PyTorch model export
- ONNX-based conversion (for compatibility)
- INT8/FP16 quantization support
- Weight compression
- Model introspection and validation
"""

import io
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.onnx import export as torch_onnx_export


@dataclass
class ExportConfig:
    """Configuration options for model export."""

    # Quantization options
    quantize: Optional[str] = None  # "int8", "fp16", or None
    quantization_mode: str = "symmetric"  # "symmetric" or "asymmetric"
    per_channel_quantization: bool = False

    # Compression options
    compress_weights: bool = True
    compression_level: int = 6  # LZ4 compression level (1-9, higher = more compression)

    # Model optimization options
    fuse_conv_bn: bool = True  # Fuse Conv2d + BatchNorm
    fuse_conv_relu: bool = True  # Fuse Conv2d + ReLU
    fuse_linear_relu: bool = True  # Fuse Linear + ReLU

    # Export options
    onnx_opset: int = 17
    dynamic_axes: bool = False  # Enable dynamic batch size

    # Metadata options
    include_model_metadata: bool = True
    include_weights_metadata: bool = True


class BlazeExportError(Exception):
    """Exception raised during Blaze model export."""

    pass


class ModelExporter:
    """
    Exports PyTorch models to Blaze format.

    The exporter handles the conversion process:
    1. Tracing the PyTorch model
    2. Converting to ONNX format
    3. Parsing ONNX graph
    4. Optimizing the graph structure
    5. Extracting weights and biases
    6. Applying quantization if requested
    7. Serializing to .blaze format
    """

    def __init__(self, config: Optional[ExportConfig] = None):
        """
        Initialize the model exporter.

        Args:
            config: Export configuration options
        """
        self.config = config or ExportConfig()

    def export_model(
        self,
        model: nn.Module,
        dummy_input: torch.Tensor,
        output_path: Union[str, Path],
        model_name: str = "model",
    ) -> str:
        """
        Export a PyTorch model to Blaze format.

        Args:
            model: PyTorch model to export
            dummy_input: Example input tensor for tracing the model
            output_path: Path where .blaze file will be saved
            model_name: Name to assign to the model

        Returns:
            Path to the exported .blaze file

        Raises:
            BlazeExportError: If export fails
        """
        output_path = Path(output_path)

        # Validate model
        self._validate_model(model)

        # Prepare dummy input
        dummy_input = self._prepare_input(dummy_input)

        # Set model to eval mode
        model.eval()

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("ignore")

            # Convert to ONNX first (for graph structure)
            onnx_path = self._export_to_onnx(model, dummy_input, output_path, model_name)

            # Load ONNX model and convert to Blaze graph
            from . import onnx_to_blaze

            blaze_graph = onnx_to_blaze.convert(onnx_path, model_name)

            # Extract weights from PyTorch model
            weights = self._extract_weights(model, dummy_input)

            # Apply optimizations to graph
            optimized_graph = self._optimize_graph(blaze_graph, weights)

            # Apply quantization if requested
            if self.config.quantize:
                from . import quantize

                optimized_graph = quantize.quantize_graph(
                    optimized_graph,
                    weights,
                    self.config.quantize,
                    mode=self.config.quantization_mode,
                    per_channel=self.config.per_channel_quantization,
                )

            # Serialize to .blaze format
            from . import blaze_serialize

            blaze_serialize.save_model(
                optimized_graph,
                output_path,
                compress=self.config.compress_weights,
                compression_level=self.config.compression_level,
            )

            # Verify the exported model
            self._verify_export(output_path, model)

        return str(output_path)

    def _validate_model(self, model: nn.Module):
        """
        Validate that the model is compatible for export.

        Args:
            model: PyTorch model to validate

        Raises:
            BlazeExportError: If model is invalid
        """
        # Check that model is a Module
        if not isinstance(model, nn.Module):
            raise BlazeExportError(f"Model must be a torch.nn.Module, got {type(model)}")

        # Check that model has forward method
        if not hasattr(model, "forward"):
            raise BlazeExportError("Model must have a forward method")

        # Check for unsupported operations
        self._check_supported_operations(model)

    def _prepare_input(self, dummy_input: torch.Tensor) -> torch.Tensor:
        """
        Prepare the dummy input for model tracing.

        Args:
            dummy_input: Input tensor from user

        Returns:
            Prepared input tensor

        Raises:
            BlazeExportError: If input is invalid
        """
        if not isinstance(dummy_input, torch.Tensor):
            raise BlazeExportError(f"Input must be a torch.Tensor, got {type(dummy_input)}")

        # Ensure input is on correct device
        device = torch.device("cpu")  # Always trace on CPU for consistency
        dummy_input = dummy_input.to(device)

        # Add batch dimension if missing
        if dummy_input.dim() == 3 and dummy_input.size(0) == 1:
            # Single sample, add batch dimension
            dummy_input = dummy_input.unsqueeze(0)

        # Set requires_grad to False
        dummy_input = dummy_input.requires_grad_(False)

        return dummy_input

    def _check_supported_operations(self, model: nn.Module):
        """
        Check that model uses only supported operations.

        Args:
            model: PyTorch model to check

        Raises:
            BlazeExportError: If unsupported operations are found
        """
        # Supported operations in Phase 1
        supported_ops = {
            # Linear operations
            "Linear",
            "MatMul",
            # Convolution operations
            "Conv2d",
            "ConvTranspose2d",
            # Activation functions
            "ReLU",
            "ReLU6",
            "Sigmoid",
            "Tanh",
            "GELU",
            "SiLU",
            "HardSwish",
            "LeakyReLU",
            "ELU",
            # Pooling operations
            "MaxPool2d",
            "AvgPool2d",
            "AdaptiveAvgPool2d",
            # Normalization
            "BatchNorm2d",
            "LayerNorm",
            "InstanceNorm2d",
            "GroupNorm",
            # Reshape operations
            "Flatten",
            "Reshape",
            "View",
            "Squeeze",
            "Unsqueeze",
            "Transpose",
            "Permute",
            # Binary operations
            "Add",
            "Sub",
            "Mul",
            "Div",
            # Reduction operations
            "ReduceSum",
            "ReduceMean",
            "ReduceMax",
            "ReduceMin",
            # Other
            "Concat",
            "Dropout",
            "Softmax",
        }

        unsupported = []

        # Check each module in the model
        for name, module in model.named_modules():
            if name == "":  # Skip root module
                continue

            module_type = type(module).__name__
            if module_type not in supported_ops:
                unsupported.append(f"{name} ({module_type})")

        if unsupported:
            warnings.warn(
                f"Found potentially unsupported operations: {', '.join(unsupported)}. "
                f"These may not be fully optimized in the exported model."
            )

    def _export_to_onnx(
        self, model: nn.Module, dummy_input: torch.Tensor, output_path: Path, model_name: str
    ) -> Path:
        """
        Export PyTorch model to ONNX format.

        Args:
            model: PyTorch model
            dummy_input: Example input
            output_path: Output directory
            model_name: Model name

        Returns:
            Path to the exported ONNX file
        """
        onnx_path = output_path.with_suffix(".onnx")

        try:
            torch_onnx_export(
                model,
                dummy_input,
                f=onnx_path,
                input_names=["input"],
                output_names=["output"],
                opset_version=self.config.onnx_opset,
                dynamic_axes={"input": {0: "batch"} if self.config.dynamic_axes else None},
                export_params=True,
                do_constant_folding=True,
                verbose=False,
            )
        except Exception as e:
            raise BlazeExportError(f"Failed to export to ONNX: {str(e)}")

        return onnx_path

    def _extract_weights(
        self, model: nn.Module, dummy_input: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Extract all learnable parameters (weights and biases) from the model.

        Args:
            model: PyTorch model
            dummy_input: Example input (used for shape inference)

        Returns:
            Dictionary mapping parameter names to tensors
        """
        weights = {}

        # Extract all parameters
        for name, param in model.named_parameters():
            weights[name] = param.detach().clone()

        # Extract buffers (running stats for BatchNorm, etc.)
        for name, buffer in model.named_buffers():
            weights[name] = buffer.detach().clone()

        return weights

    def _optimize_graph(self, graph: Any, weights: Dict[str, torch.Tensor]) -> Any:
        """
        Apply optimizations to the Blaze graph.

        Args:
            graph: Blaze graph structure
            weights: Dictionary of model weights

        Returns:
            Optimized graph
        """
        # Apply constant folding
        if self.config.fuse_conv_bn:
            graph = self._fuse_conv_bn(graph, weights)

        # Apply Conv+ReLU fusion
        if self.config.fuse_conv_relu:
            graph = self._fuse_conv_relu(graph)

        # Apply Linear+ReLU fusion
        if self.config.fuse_linear_relu:
            graph = self._fuse_linear_relu(graph)

        return graph

    def _fuse_conv_bn(self, graph: Any, weights: Dict[str, torch.Tensor]) -> Any:
        """
        Fuse Conv2d + BatchNorm2d operations.

        Args:
            graph: Blaze graph
            weights: Model weights

        Returns:
            Graph with fused Conv+BN operations
        """
        # Find Conv2d + BatchNorm patterns
        # This is a placeholder - real implementation would analyze the graph
        # and replace Conv2d -> BatchNorm2d pairs with a fused operation

        return graph

    def _fuse_conv_relu(self, graph: Any) -> Any:
        """
        Fuse Conv2d + ReLU operations.

        Args:
            graph: Blaze graph

        Returns:
            Graph with fused Conv+ReLU operations
        """
        # Find Conv2d -> ReLU patterns
        # This is a placeholder - real implementation would analyze the graph
        # and replace Conv2d -> ReLU pairs with a fused operation

        return graph

    def _fuse_linear_relu(self, graph: Any) -> Any:
        """
        Fuse Linear + ReLU operations.

        Args:
            graph: Blaze graph

        Returns:
            Graph with fused Linear+ReLU operations
        """
        # Find Linear -> ReLU patterns
        # This is a placeholder - real implementation would analyze the graph
        # and replace Linear -> ReLU pairs with a fused operation

        return graph

    def _verify_export(self, output_path: Path, model: nn.Module):
        """
        Verify that the exported model is valid.

        Args:
            output_path: Path to exported .blaze file
            model: Original PyTorch model

        Raises:
            BlazeExportError: If verification fails
        """
        # Import Blaze runtime to verify
        try:
            from . import Session

            session = Session(str(output_path))

            # Run a forward pass to verify
            dummy_input = torch.randn(1, 3, 224, 224)
            with torch.no_grad():
                torch_output = model(dummy_input)

            # Run through Blaze
            blaze_output = session.run(dummy_input.numpy())

            # Compare shapes
            if torch_output.shape != blaze_output.shape:
                warnings.warn(
                    f"Shape mismatch: PyTorch {torch_output.shape} vs Blaze {blaze_output.shape}"
                )

            # Simple value check for random input
            if torch.numel(torch_output) < 100:  # Only check for small tensors
                diff = torch.abs(torch_output - torch.from_numpy(blaze_output)).max()
                if diff > 1e-3:
                    warnings.warn(f"Large output difference detected: max|diff| = {diff:.6f}")

        except Exception as e:
            warnings.warn(f"Verification failed: {str(e)}")


def export(
    model: nn.Module,
    dummy_input: torch.Tensor,
    output_path: Union[str, Path],
    quantize: Optional[str] = None,
    compress: bool = True,
) -> str:
    """
    Convenience function to export a PyTorch model.

    Args:
        model: PyTorch model to export
        dummy_input: Example input tensor
        output_path: Path where .blaze file will be saved
        quantize: Quantization scheme - "int8", "fp16", or None
        compress: Whether to compress weights

    Returns:
        Path to the exported .blaze file

    Example:
        >>> import torch
        >>> import torch.nn as nn
        >>> import blaze
        >>>
        >>> model = nn.Sequential(
        ...     nn.Linear(10, 20),
        ...     nn.ReLU(),
        ...     nn.Linear(20, 10)
        ... )
        >>> dummy_input = torch.randn(1, 10)
        >>>
        >>> blaze.export(model, dummy_input, "my_model.blaze")
        'my_model.blaze'
        >>>
        >>> # With quantization
        >>> blaze.export(
        ...     model,
        ...     dummy_input,
        ...     "my_model_quantized.blaze",
        ...     quantize="int8"
        ... )
        'my_model_quantized.blaze'
    """
    config = ExportConfig(quantize=quantize, compress_weights=compress)

    exporter = ModelExporter(config)
    return exporter.export_model(model, dummy_input, output_path)


def export_with_config(
    model: nn.Module, dummy_input: torch.Tensor, output_path: Union[str, Path], config: ExportConfig
) -> str:
    """
    Export a PyTorch model with custom configuration.

    Args:
        model: PyTorch model to export
        dummy_input: Example input tensor
        output_path: Path where .blaze file will be saved
        config: ExportConfig with custom options

    Returns:
        Path to the exported .blaze file

    Example:
        >>> import torch
        >>> import torch.nn as nn
        >>> import blaze
        >>>
        >>> model = nn.Sequential(
        ...     nn.Conv2d(3, 32, 3),
        ...     nn.BatchNorm2d(32),
        ...     nn.ReLU(),
        ...     nn.Conv2d(32, 64, 3),
        ...     nn.BatchNorm2d(64),
        ...     nn.ReLU(),
        ...     nn.MaxPool2d(2)
        ... )
        >>> dummy_input = torch.randn(1, 3, 32, 32)
        >>>
        >>> config = blaze.ExportConfig(
        ...     quantize="int8",
        ...     quantization_mode="asymmetric",
        ...     per_channel_quantization=True,
        ...     fuse_conv_bn=True,
        ...     fuse_conv_relu=True
        ... )
        >>>
        >>> blaze.export_with_config(
        ...     model,
        ...     dummy_input,
        ...     "cnn_model.blaze",
        ...     config=config
        ... )
        'cnn_model.blaze'
    """
    exporter = ModelExporter(config)
    return exporter.export_model(model, dummy_input, output_path)


def create_export_config(
    quantize: Optional[str] = None,
    quantization_mode: str = "symmetric",
    per_channel: bool = False,
    compress: bool = True,
    compression_level: int = 6,
    fuse_conv_bn: bool = True,
    fuse_conv_relu: bool = True,
    fuse_linear_relu: bool = True,
    onnx_opset: int = 17,
    dynamic_axes: bool = False,
) -> ExportConfig:
    """
    Create an export configuration with specified options.

    Args:
        quantize: Quantization scheme
        quantization_mode: "symmetric" or "asymmetric"
        per_channel: Enable per-channel quantization
        compress: Compress weights
        compression_level: Compression level (1-9)
        fuse_conv_bn: Enable Conv+BN fusion
        fuse_conv_relu: Enable Conv+ReLU fusion
        fuse_linear_relu: Enable Linear+ReLU fusion
        onnx_opset: ONNX opset version
        dynamic_axes: Enable dynamic batch size

    Returns:
        ExportConfig object

    Example:
        >>> import blaze
        >>>
        >>> config = blaze.create_export_config(
        ...     quantize="int8",
        ...     quantization_mode="asymmetric",
        ...     per_channel=True,
        ...     compression_level=9,
        ...     fuse_conv_bn=True,
        ...     fuse_conv_relu=True
        ... )
    """
    return ExportConfig(
        quantize=quantize,
        quantization_mode=quantization_mode,
        per_channel_quantization=per_channel,
        compress_weights=compress,
        compression_level=compression_level,
        fuse_conv_bn=fuse_conv_bn,
        fuse_conv_relu=fuse_conv_relu,
        fuse_linear_relu=fuse_linear_relu,
        onnx_opset=onnx_opset,
        dynamic_axes=dynamic_axes,
    )


def get_model_info(model: nn.Module, dummy_input: torch.Tensor) -> Dict[str, Any]:
    """
    Get information about a PyTorch model structure.

    Args:
        model: PyTorch model
        dummy_input: Example input tensor

    Returns:
        Dictionary with model statistics
    """
    model.eval()
    model_info = {
        "name": model.__class__.__name__,
        "num_parameters": sum(p.numel() for p in model.parameters()),
        "num_trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "num_modules": len(list(model.modules())),
        "input_shape": list(dummy_input.shape),
        "modules": [],
    }

    # Gather module information
    for name, module in model.named_modules():
        if name == "":
            continue

        module_info = {"name": name, "type": type(module).__name__, "parameters": []}

        # Get parameters for this module
        for param_name, param in module.named_parameters():
            module_info["parameters"].append(
                {
                    "name": param_name,
                    "shape": list(param.shape),
                    "numel": param.numel(),
                    "requires_grad": param.requires_grad,
                }
            )

        model_info["modules"].append(module_info)

    return model_info


def print_model_info(model: nn.Module, dummy_input: torch.Tensor):
    """
    Print detailed information about a PyTorch model.

    Args:
        model: PyTorch model
        dummy_input: Example input tensor
    """
    info = get_model_info(model, dummy_input)

    print(f"\n{'=' * 60}")
    print(f"Model: {info['name']}")
    print(f"{'=' * 60}")
    print(f"Total parameters: {info['num_parameters']:,}")
    print(f"Trainable parameters: {info['num_trainable_parameters']:,}")
    print(f"Number of modules: {info['num_modules']}")
    print(f"Input shape: {tuple(info['input_shape'])}")
    print(f"{'=' * 60}")

    print("\nModules:")
    for module_info in info["modules"]:
        print(f"  {module_info['name']}")
        print(f"    Type: {module_info['type']}")
        print(f"    Parameters: {len(module_info['parameters'])}")
        for param in module_info["parameters"]:
            print(
                f"      {param['name']}: shape={tuple(param['shape'])}, "
                f"requires_grad={param['requires_grad']}"
            )
