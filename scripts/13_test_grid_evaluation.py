"""Test grid evaluation on a shape from database."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
import numpy as np
import matplotlib.pyplot as plt
from shape_gen.networks.occupancy_network import OccupancyAutoDecoder
from shape_gen.rendering.grid_evaluator import evaluate_occupancy_grid
from shape_gen.db.session import get_session
from shape_gen.db.models import LatentShapeCode


def main():
    print("🚀 TESTING GRID EVALUATION")
    print("=" * 70)

    # Load occupancy model
    print("📁 Loading occupancy model...")
    checkpoint = torch.load('checkpoints/best_model_balanced.pt', map_location='cpu')

    model = OccupancyAutoDecoder(
        latent_dim=256,
        hidden_dim=512,
        num_frequencies=6,
        num_layers=6,
        skip_connection_at=3,
    )
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    print("✅ Model loaded")

    # Get a latent code from database
    with get_session() as session:
        code = session.query(LatentShapeCode).first()
        if not code:
            print("❌ No latent code found!")
            return
        latent = torch.tensor(code.latent_vector)
        print(f"✅ Using shape_id={code.shape_id}, latent_dim={len(latent)}")

    # Evaluate grid at low resolution for testing
    print("\n📊 Evaluating occupancy grid...")
    occupancy_grid, axis = evaluate_occupancy_grid(
        occupancy_model=model,
        shape_latent=latent,
        resolution=32,  # Low res for fast test
        batch_size=4096,
        device="cpu",
        verbose=True,
    )

    # Show statistics
    print("\n📊 Grid Statistics:")
    print(f"  Shape: {occupancy_grid.shape}")
    print(f"  Min: {occupancy_grid.min():.4f}")
    print(f"  Max: {occupancy_grid.max():.4f}")
    print(f"  Mean: {occupancy_grid.mean():.4f}")
    print(f"  Inside ratio: {(occupancy_grid > 0.5).mean():.2%}")

    # Visualize slices
    print("\n📊 Visualizing slices...")
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))

    slice_indices = [8, 12, 16, 20, 24, 28]
    for i, idx in enumerate(slice_indices):
        row = i // 3
        col = i % 3
        axes[row, col].imshow(occupancy_grid[idx, :, :], cmap='RdBu', origin='lower', vmin=0, vmax=1)
        axes[row, col].set_title(f'Slice z={axis[idx]:.2f}')
        axes[row, col].axis('off')

    plt.tight_layout()
    plt.savefig('checkpoints/grid_slices_test.png')
    print(f"📊 Plot saved to: checkpoints/grid_slices_test.png")
    plt.show()

    print("\n✅ Grid evaluation test complete!")


if __name__ == "__main__":
    main()