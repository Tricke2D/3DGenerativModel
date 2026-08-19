"""Evaluate occupancy network on full 3D grid for mesh extraction."""
import torch
import numpy as np
from pathlib import Path
import time


def build_evaluation_grid(resolution: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """
    Build 3D uniform grid in cube [-1, 1]^3.

    Args:
        resolution: Number of points per axis

    Returns:
        grid_points: (resolution^3, 3) array of coordinates
        axis: (resolution,) array of axis values
    """
    axis = np.linspace(-1.0, 1.0, resolution)
    xx, yy, zz = np.meshgrid(axis, axis, axis, indexing="ij")
    grid_points = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1)
    return grid_points, axis


@torch.no_grad()
def evaluate_occupancy_grid(
        occupancy_model,
        shape_latent: torch.Tensor,
        resolution: int = 64,  # Start with 64 for speed
        batch_size: int = 32768,
        device: str = "cpu",
        verbose: bool = True,
) -> np.ndarray:
    """
    Evaluate occupancy network on full 3D grid.

    Args:
        occupancy_model: Trained occupancy network
        shape_latent: (latent_dim,) latent code
        resolution: Grid resolution per axis
        batch_size: Points per batch (to avoid OOM)
        device: Device to run on
        verbose: Print progress

    Returns:
        occupancy_grid: (resolution, resolution, resolution) occupancy values [0,1]
    """
    if verbose:
        print(f"📊 Evaluating grid {resolution}³ = {resolution ** 3:,} points...")
        start_time = time.time()

    occupancy_model.eval()

    # Build grid
    grid_points, axis = build_evaluation_grid(resolution)
    grid_tensor = torch.from_numpy(grid_points).float().to(device)

    # Expand latent to match batch
    if shape_latent.dim() == 1:
        shape_latent = shape_latent.unsqueeze(0)
    latent_expanded = shape_latent.to(device)

    # Evaluate in batches
    occupancy_values = []
    n_points = len(grid_tensor)

    for start_idx in range(0, n_points, batch_size):
        end_idx = min(start_idx + batch_size, n_points)
        chunk = grid_tensor[start_idx:end_idx].unsqueeze(0)  # (1, chunk_size, 3)

        logits = occupancy_model(chunk, latent_expanded)
        occupancy = torch.sigmoid(logits).squeeze().cpu().numpy()

        # Ensure correct shape
        if occupancy.ndim == 0:
            occupancy = np.array([occupancy])
        occupancy_values.append(occupancy)

        if verbose and (start_idx // batch_size) % 10 == 0:
            progress = (end_idx / n_points) * 100
            print(f"  Progress: {progress:.1f}%")

    occupancy_flat = np.concatenate(occupancy_values)
    occupancy_grid = occupancy_flat.reshape(resolution, resolution, resolution)

    if verbose:
        elapsed = time.time() - start_time
        print(f"  ✅ Grid evaluated in {elapsed:.2f}s")
        print(f"  Occupancy range: [{occupancy_grid.min():.4f}, {occupancy_grid.max():.4f}]")
        print(f"  Inside ratio: {(occupancy_grid > 0.5).mean():.2%}")

    return occupancy_grid, axis