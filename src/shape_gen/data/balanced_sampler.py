"""Balanced point sampling for imbalanced shapes."""
import numpy as np
from typing import Tuple


def balance_occupancy_points(
        points: np.ndarray,
        labels: np.ndarray,
        target_ratio: float = 0.5,
        n_total: int = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Balance INSIDE/OUTSIDE ratio in occupancy points.

    Args:
        points: (N, 3) array of points
        labels: (N,) array of labels (1=INSIDE, 0=OUTSIDE)
        target_ratio: Target INSIDE ratio (default 0.5)
        n_total: Total points after balancing (default same as input)

    Returns:
        Balanced points and labels
    """
    # Split inside/outside
    inside_mask = labels == 1
    outside_mask = labels == 0

    inside_points = points[inside_mask]
    outside_points = points[outside_mask]
    inside_labels = labels[inside_mask]
    outside_labels = labels[outside_mask]

    n_inside = len(inside_points)
    n_outside = len(outside_points)
    n_total = n_total or (n_inside + n_outside)

    # Target counts
    n_inside_target = int(n_total * target_ratio)
    n_outside_target = n_total - n_inside_target

    # Sample with replacement if not enough
    if n_inside == 0:
        # No inside points, take all outside
        sampled_outside = outside_points[np.random.choice(n_outside, n_total, replace=True)]
        return sampled_outside, np.zeros(n_total, dtype=np.int8)

    # Sample inside
    if n_inside < n_inside_target:
        sampled_inside = inside_points[np.random.choice(n_inside, n_inside_target, replace=True)]
        sampled_inside_labels = np.ones(n_inside_target, dtype=np.int8)
    else:
        idx = np.random.choice(n_inside, n_inside_target, replace=False)
        sampled_inside = inside_points[idx]
        sampled_inside_labels = inside_labels[idx]

    # Sample outside
    if n_outside < n_outside_target:
        sampled_outside = outside_points[np.random.choice(n_outside, n_outside_target, replace=True)]
        sampled_outside_labels = np.zeros(n_outside_target, dtype=np.int8)
    else:
        idx = np.random.choice(n_outside, n_outside_target, replace=False)
        sampled_outside = outside_points[idx]
        sampled_outside_labels = outside_labels[idx]

    # Combine
    balanced_points = np.concatenate([sampled_inside, sampled_outside], axis=0)
    balanced_labels = np.concatenate([sampled_inside_labels, sampled_outside_labels], axis=0)

    # Shuffle
    shuffle_idx = np.random.permutation(len(balanced_points))
    return balanced_points[shuffle_idx], balanced_labels[shuffle_idx]


def get_class_weights(labels: np.ndarray) -> np.ndarray:
    """
    Compute class weights for weighted loss.
    """
    n_inside = (labels == 1).sum()
    n_outside = (labels == 0).sum()
    n_total = len(labels)

    weight_inside = n_total / (2 * n_inside) if n_inside > 0 else 1.0
    weight_outside = n_total / (2 * n_outside) if n_outside > 0 else 1.0

    weights = np.ones_like(labels, dtype=np.float32)
    weights[labels == 1] = weight_inside
    weights[labels == 0] = weight_outside

    return weights