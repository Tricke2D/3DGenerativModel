"""Test occupancy network forward pass."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
from shape_gen.networks.occupancy_network import OccupancyAutoDecoder


def test_forward_pass():
    print("🚀 Testing OccupancyAutoDecoder forward pass...")

    # Create model
    model = OccupancyAutoDecoder(
        latent_dim=128,
        hidden_dim=512,
        num_frequencies=6,
        num_layers=8,
        skip_connection_at=4,
    )

    # Create dummy inputs
    batch_size = 2
    num_points = 1024

    xyz = torch.randn(batch_size, num_points, 3)  # Random coordinates
    latent = torch.randn(batch_size, 128)  # Random latent codes

    print(f"Input:")
    print(f"  xyz shape: {xyz.shape}")
    print(f"  latent shape: {latent.shape}")

    # Forward pass
    output = model(xyz, latent)

    print(f"\nOutput:")
    print(f"  logits shape: {output.shape}")
    print(f"  logits range: [{output.min().item():.4f}, {output.max().item():.4f}]")

    # Apply sigmoid for occupancy probability
    occupancy = torch.sigmoid(output)
    print(f"  occupancy range: [{occupancy.min().item():.4f}, {occupancy.max().item():.4f}]")

    # Count parameters
    total_params = model.count_parameters()
    print(f"\nModel parameters: {total_params:,}")
    print(f"  (≈{total_params / 1_000_000:.2f}M)")

    # Test gradient flow
    target = torch.randint(0, 2, (batch_size, num_points, 1)).float()
    loss_fn = torch.nn.BCEWithLogitsLoss()
    loss = loss_fn(output, target)
    loss.backward()

    print(f"\nGradient test:")
    print(f"  Loss: {loss.item():.4f}")
    print(f"  First layer weight gradient norm: {model.layers[0].weight.grad.norm().item():.4f}")
    print(f"  ✅ Gradient flows successfully!")

    print("\n✅ Forward pass test complete!")


if __name__ == "__main__":
    test_forward_pass()