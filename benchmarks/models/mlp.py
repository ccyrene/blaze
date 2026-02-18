```path/to/blaze/benchmarks/models/mlp.py# Benchmark MLP Model
#
# A simple Multi-Layer Perceptron for testing Blaze AI compiler performance
# This model tests Linear layers and activation functions

import torch
import torch.nn as nn


class BenchmarkMLP(nn.Module):
    """
    Simple MLP — tests Linear + activation

    Architecture:
    - Input: 784 (28x28 flattened MNIST-like)
    - Hidden1: 512 with ReLU
    - Hidden2: 256 with ReLU
    - Output: 10 with softmax (for classification)
    """

    def __init__(self, input_size: int = 784, hidden_sizes: list = [512, 256], num_classes: int = 10):
        super().__init__()

        # Build layers sequentially
        layers = []

        prev_size = input_size
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            prev_size = hidden_size

        # Output layer
        layers.append(nn.Linear(prev_size, num_classes))

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        """
        Forward pass through the MLP

        Args:
            x: Input tensor of shape (batch_size, input_size)

        Returns:
            Output tensor of shape (batch_size, num_classes)
        """
        return self.net(x)


class SimpleMLP(nn.Module):
    """
    Even simpler MLP for quick testing

    Architecture:
    - Input: 10
    - Hidden: 20 with ReLU
    - Output: 5
    """

    def __init__(self, input_size: int = 10, hidden_size: int = 20, output_size: int = 5):
        super().__init__()

        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x


class DeepMLP(nn.Module):
    """
    Deeper MLP for testing optimization passes

    Architecture:
    - Input: 784
    - Hidden1: 512 with ReLU
    - Hidden2: 256 with ReLU
    - Hidden3: 128 with ReLU
    - Hidden4: 64 with ReLU
    - Output: 10
    """

    def __init__(self, input_size: int = 784, num_classes: int = 10):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_size, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.net(x)


def create_benchmark_mlp(model_type: str = "standard"):
    """
    Factory function to create different MLP variants

    Args:
        model_type: "standard", "simple", or "deep"

    Returns:
        MLP model instance
    """
    if model_type == "simple":
        return SimpleMLP()
    elif model_type == "deep":
        return DeepMLP()
    else:
        return BenchmarkMLP()


if __name__ == "__main__":
    # Test the models
    print("Testing BenchmarkMLP...")
    model = BenchmarkMLP()

    # Test with dummy input
    dummy_input = torch.randn(1, 784)
    output = model(dummy_input)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")

    # Count parameters
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {num_params:,}")

    # Test simple MLP
    print("\nTesting SimpleMLP...")
    simple_model = SimpleMLP()
    dummy_input = torch.randn(1, 10)
    output = simple_model(dummy_input)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")

    # Count parameters
    num_params = sum(p.numel() for p in simple_model.parameters())
    print(f"Total parameters: {num_params:,}")

    # Test deep MLP
    print("\nTesting DeepMLP...")
    deep_model = DeepMLP()
    dummy_input = torch.randn(1, 784)
    output = deep_model(dummy_input)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")

    # Count parameters
    num_params = sum(p.numel() for p in deep_model.parameters())
    print(f"Total parameters: {num_params:,}")
