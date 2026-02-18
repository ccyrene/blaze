"""CNN Benchmark Model

A CNN model for benchmarking Blaze against other frameworks.
This model tests conv2d + batch norm + relu + pooling operations.
"""

import torch
import torch.nn as nn


class BenchmarkCNN(nn.Module):
    """CNN — tests Conv2d + BN + Pooling"""

    def __init__(self):
        super().__init__()

        # Feature extractor
        self.features = nn.Sequential(
            # Conv Block 1
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            # Conv Block 2
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Conv Block 3
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Conv Block 4
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )

        # Classifier
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def create_cnn_model():
    """Factory function to create a CNN model instance"""
    return BenchmarkCNN()


def get_model_info():
    """Returns information about the model structure"""
    model = create_cnn_model()

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Create dummy input
    dummy_input = torch.randn(1, 3, 224, 224)

    # Get forward pass
    with torch.no_grad():
        output = model(dummy_input)

    info = {
        "name": "CNN",
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "input_shape": list(dummy_input.shape),
        "output_shape": list(output.shape),
        "num_layers": len(list(model.named_modules())),
        "layers": [name for name, _ in model.named_modules()],
    }

    return info


if __name__ == "__main__":
    # Print model information
    info = get_model_info()
    print("CNN Model Information")
    print("=" * 50)
    print(f"Name: {info['name']}")
    print(f"Total Parameters: {info['total_parameters']:,}")
    print(f"Trainable Parameters: {info['trainable_parameters']:,}")
    print(f"Input Shape: {info['input_shape']}")
    print(f"Output Shape: {info['output_shape']}")
    print(f"Number of Layers: {info['num_layers']}")

    print("\nLayer Structure:")
    for i, layer_name in enumerate(info["layers"]):
        print(f"  {i + 1}. {layer_name}")

    # Test forward pass
    model = create_cnn_model()
    model.eval()
    dummy_input = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        output = model(dummy_input)
    print(f"\nForward pass output shape: {list(output.shape)}")
