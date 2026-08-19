"""Point sampling strategies for occupancy learning."""
import numpy as np
import trimesh


def sample_uniform_points(n_points: int) -> np.ndarray:
    """
    Sample random uniform points in cube [-1, 1]^3.

    Args:
        n_points: Number of points to sample

    Returns:
        Array of shape (n_points, 3)
    """
    return np.random.uniform(-1.0, 1.0, size=(n_points, 3))


def sample_near_surface_points(mesh: trimesh.Trimesh, n_points: int, sigma: float) -> np.ndarray:
    """
    Sample points on mesh surface with Gaussian noise.

    Args:
        mesh: Trimesh object
        n_points: Number of points to sample
        sigma: Standard deviation of Gaussian noise

    Returns:
        Array of shape (n_points, 3)
    """
    surface_points, _ = trimesh.sample.sample_surface(mesh, n_points)
    noise = np.random.normal(scale=sigma, size=surface_points.shape)
    return surface_points + noise


def build_sampling_batch(mesh: trimesh.Trimesh, total_points: int = 100_000) -> np.ndarray:
    """
    Combine sampling strategies:
    - 30% uniform volume points
    - 70% near-surface points (split between two sigma scales)

    Args:
        mesh: Trimesh object
        total_points: Total number of points to sample

    Returns:
        Array of shape (total_points, 3)
    """
    n_uniform = int(total_points * 0.30)
    n_surface_coarse = int(total_points * 0.35)
    n_surface_fine = total_points - n_uniform - n_surface_coarse

    points = np.concatenate([
        sample_uniform_points(n_uniform),
        sample_near_surface_points(mesh, n_surface_coarse, sigma=0.10),
        sample_near_surface_points(mesh, n_surface_fine, sigma=0.01),
    ], axis=0)

    # Clip to ensure points stay within [-1, 1]^3
    return np.clip(points, -1.0, 1.0)