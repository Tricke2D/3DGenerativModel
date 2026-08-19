"""Mesh loading and normalization utilities."""
import trimesh
import numpy as np
from pathlib import Path


def load_and_normalize_mesh(mesh_path: Path) -> trimesh.Trimesh:
    """
    Load mesh from file (.obj/.off) and normalize:
    1. Center mesh at origin (0,0,0) using bounding box center.
    2. Scale so the longest bounding box side = 2 (fits in [-1,1]^3).
    """
    mesh = trimesh.load(mesh_path, force="mesh")

    # Step 1: center at origin
    center = mesh.bounding_box.centroid
    mesh.apply_translation(-center)

    # Step 2: scale to unit cube
    max_extent = np.max(mesh.bounding_box.extents)
    scale_factor = 2.0 / max_extent
    mesh.apply_scale(scale_factor)

    return mesh


def check_watertight(mesh: trimesh.Trimesh) -> bool:
    """Check if mesh is watertight (closed, no holes)."""
    return mesh.is_watertight


def get_mesh_info(mesh: trimesh.Trimesh) -> dict:
    """Get basic mesh information."""
    return {
        "num_vertices": len(mesh.vertices),
        "num_faces": len(mesh.faces),
        "is_watertight": mesh.is_watertight,
        "volume": mesh.volume if mesh.is_watertight else None,
        "bounds": mesh.bounds.tolist(),
    }