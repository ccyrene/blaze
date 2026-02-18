```path/to/blaze/benchmarks/models/resnet_mini.py# Mini ResNet Benchmark Model
#
# This module implements a simplified ResNet architecture for benchmarking purposes.
# It tests residual connections, convolutions, batch normalization, and pooling.

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """
    Basic residual block with two 3x3 convolutions.

    Structure:
    - Conv 3x3 -> BatchNorm -> ReLU
    - Conv 3x3 -> BatchNorm
    - Skip connection
    - ReLU after adding skip connection
    """

    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += identity
        out = self.relu(out)

        return out


class MiniResNet(nn.Module):
    """
    Mini ResNet for benchmarking.

    Architecture:
    - Stem: Conv 3x3 -> BatchNorm -> ReLU
    - Residual blocks: 2 blocks
    - Global average pooling
    - Linear classifier

    This architecture tests:
    - 2D convolutions
    - Batch normalization
    - Residual connections (skip connections)
    - Global average pooling
    - Linear layer
    - ReLU activations
    """

    def __init__(self, num_classes=10, channels=64):
        super().__init__()

        # Stem: initial convolution
        self.stem = nn.Sequential(
            nn.Conv2d(3, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

        # Residual blocks
        self.blocks = nn.Sequential(
            ResidualBlock(channels),
            ResidualBlock(channels)
        )

        # Global average pooling
        self.pool = nn.AdaptiveAvgPool2d(1)

        # Classifier
        self.fc = nn.Linear(channels, num_classes)

    def forward(self, x):
        # Initial convolution
        x = self.stem(x)

        # Residual blocks
        x = self.blocks(x)

        # Global average pooling
        x = self.pool(x)

        # Flatten
        x = torch.flatten(x, 1)

        # Classification
        x = self.fc(x)

        return x


class ResNet18Mini(nn.Module):
    """
    Slightly larger ResNet for more comprehensive benchmarking.

    This version has more channels and blocks for better testing.
    """

    def __init__(self, num_classes=10):
        super().__init__()

        self.in_channels = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, out_channels, blocks, stride=1):
        layers = []
        layers.append(nn.Conv2d(self.in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False))
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        self.in_channels = out_channels

        for _ in range(blocks):
            layers.append(nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False))
            layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False))
            layers.append(nn.BatchNorm2d(out_channels))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x


def create_miniresnet(variant='mini', num_classes=10):
    """
    Factory function to create a Mini ResNet model.

    Args:
        variant: 'mini' for simple version, '18' for larger version
        num_classes: Number of output classes

    Returns:
        MiniResNet or ResNet18Mini model
    """
    if variant == 'mini':
        return MiniResNet(num_classes=num_classes)
    elif variant == '18':
        return ResNet18Mini(num_classes=num_classes)
    else:
        raise ValueError(f"Unknown variant: {variant}. Use 'mini' or '18'")


def get_model_info(model):
    """
    Get information about the model for benchmarking.

    Returns:
        Dictionary with model statistics
    """
    total_params = sum(p.numel() for p in model.parameters())

    # Count operations by type
    conv_layers = 0
    bn_layers = 0
    relu_layers = 0
    linear_layers = 0
    pooling_layers = 0

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            conv_layers += 1
        elif isinstance(module, nn.BatchNorm2d):
            bn_layers += 1
        elif isinstance(module, nn.ReLU):
            relu_layers += 1
        elif isinstance(module, nn.Linear):
            linear_layers += 1
        elif isinstance(module, (nn.MaxPool2d, nn.AvgPool2d, nn.AdaptiveAvgPool2d)):
            pooling_layers += 1

    return {
        'total_parameters': total_params,
        'conv_layers': conv_layers,
        'batch_norm_layers': bn_layers,
        'relu_layers': relu_layers,
        'linear_layers': linear_layers,
        'pooling_layers': pooling_layers,
    }


if __name__ == '__main__':
    # Test the models
    print("Testing Mini ResNet models...")

    # Test input sizes
    batch_size = 4
    input_size_64 = (batch_size, 3, 64, 64)  # ImageNet-like smaller
    input_size_224 = (batch_size, 3, 224, 224)  # Standard size

    # Test Mini ResNet
    model_mini = create_miniresnet('mini', num_classes=10)
    info_mini = get_model_info(model_mini)

    print(f"\nMini ResNet Info:")
    print(f"  Total parameters: {info_mini['total_parameters']:,}")
    print(f"  Conv layers: {info_mini['conv_layers']}")
    print(f"  BN layers: {info_mini['batch_norm_layers']}")
    print(f"  ReLU layers: {info_mini['relu_layers']}")
    print(f"  Linear layers: {info_mini['linear_layers']}")
    print(f"  Pooling layers: {info_mini['pooling_layers']}")

    x = torch.randn(*input_size_64)
    output = model_mini(x)
    print(f"  Input shape: {x.shape}")
    print(f"  Output shape: {output.shape}")

    # Test ResNet-18 Mini
    model_18 = create_miniresnet('18', num_classes=10)
    info_18 = get_model_info(model_18)

    print(f"\nResNet-18 Mini Info:")
    print(f"  Total parameters: {info_18['total_parameters']:,}")
    print(f"  Conv layers: {info_18['conv_layers']}")
    print(f"  BN layers: {info_18['batch_norm_layers']}")
    print(f"  ReLU layers: {info_18['relu_layers']}")
    print(f"  Linear layers: {info_18['linear_layers']}")
    print(f"  Pooling layers: {info_18['pooling_layers']}")

    x = torch.randn(*input_size_224)
    output = model_18(x)
    print(f"  Input shape: {x.shape}")
    print(f"  Output shape: {output.shape}")

    print("\n✓ All models initialized successfully!")
