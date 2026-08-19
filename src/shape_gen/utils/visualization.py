"""Visualization utilities for debugging."""
import matplotlib.pyplot as plt
import numpy as np


def plot_occupancy_points(points: np.ndarray, labels: np.ndarray, title: str = "Occupancy Sanity Check"):
    """
    Plot 3D occupancy points with colors.

    Args:
        points: Array of shape (N, 3)
        labels: Array of shape (N,) with 1=INSIDE, 0=OUTSIDE
        title: Plot title
    """
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    inside = points[labels == 1]
    outside = points[labels == 0]

    if len(inside) > 0:
        ax.scatter(inside[:, 0], inside[:, 1], inside[:, 2],
                   c="red", s=5, alpha=0.5, label=f"INSIDE ({len(inside)})")
    if len(outside) > 0:
        ax.scatter(outside[:, 0], outside[:, 1], outside[:, 2],
                   c="blue", s=2, alpha=0.2, label=f"OUTSIDE ({len(outside)})")

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_title(title)
    ax.legend()
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_zlim(-1, 1)
    plt.show()


def plot_slice(points: np.ndarray, labels: np.ndarray, z_value: float = 0.0,
               title: str = "Occupancy Slice"):
    """
    Plot 2D slice of occupancy at given z-value.

    Args:
        points: Array of shape (N, 3)
        labels: Array of shape (N,)
        z_value: Z-coordinate for slice
        title: Plot title
    """
    # Filter points near z_value
    z_threshold = 0.05
    mask = np.abs(points[:, 2] - z_value) < z_threshold
    slice_points = points[mask]
    slice_labels = labels[mask]

    if len(slice_points) == 0:
        print(f"No points found near z={z_value}")
        return

    fig, ax = plt.subplots(figsize=(8, 8))

    inside = slice_points[slice_labels == 1]
    outside = slice_points[slice_labels == 0]

    if len(inside) > 0:
        ax.scatter(inside[:, 0], inside[:, 1],
                   c="red", s=10, alpha=0.5, label=f"INSIDE ({len(inside)})")
    if len(outside) > 0:
        ax.scatter(outside[:, 0], outside[:, 1],
                   c="blue", s=5, alpha=0.2, label=f"OUTSIDE ({len(outside)})")

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title(f"{title} at z={z_value:.2f}")
    ax.legend()
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_aspect('equal')
    plt.show()