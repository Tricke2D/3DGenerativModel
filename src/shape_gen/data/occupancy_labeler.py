"""Occupancy labeling for 3D points."""
import trimesh
import numpy as np
from mesh_to_sdf import mesh_to_sdf


def label_occupancy(mesh: trimesh.Trimesh, points: np.ndarray) -> np.ndarray:
    """
    Label points as INSIDE (1) or OUTSIDE (0) relative to mesh.

    Uses mesh-to-sdf which works for non-watertight meshes.

    Args:
        mesh: Trimesh object
        points: Array of shape (N, 3)

    Returns:
        Array of shape (N,) with 1 for INSIDE, 0 for OUTSIDE
    """
    sdf_values = mesh_to_sdf(
        mesh,
        points,
        surface_point_method="scan",  # Robust for non-watertight meshes
        sign_method="normal",
    )
    return (sdf_values < 0).astype(np.int8)