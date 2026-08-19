"""Balanced occupancy dataset with class weighting."""
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path


class BalancedShapeOccupancyDataset(Dataset):
    """
    Dataset with balanced sampling of INSIDE/OUTSIDE points.
    Ensures each batch has ~50% INSIDE points.
    """

    def __init__(
            self,
            cache_dir: Path,
            shape_ids: list[int],
            points_per_batch: int = 4096,
            balance_ratio: float = 0.5,  # Target INSIDE ratio
            cache_suffix: str = "_occupancy",
    ):
        self.cache_dir = Path(cache_dir)
        self.shape_ids = shape_ids
        self.points_per_batch = points_per_batch
        self.balance_ratio = balance_ratio
        self.cache_suffix = cache_suffix

        # Load all data
        self.all_points = []
        self.all_labels = []
        self.shape_id_map = {}

        for shape_id in shape_ids:
            cache_file = self.cache_dir / f"shape_{shape_id}{cache_suffix}.npz"
            if not cache_file.exists():
                raise FileNotFoundError(f"Cache file not found: {cache_file}")

            cached = np.load(cache_file)
            points = cached["points"]
            labels = cached["labels"]

            # Store with shape_id
            self.all_points.append(points)
            self.all_labels.append(labels)
            self.shape_id_map[shape_id] = len(self.all_points) - 1

    def __len__(self) -> int:
        return len(self.shape_ids)

    def __getitem__(self, idx: int):
        shape_id = self.shape_ids[idx]
        data_idx = self.shape_id_map[shape_id]

        points = self.all_points[data_idx]
        labels = self.all_labels[data_idx]

        # Separate INSIDE and OUTSIDE
        inside_mask = labels == 1
        outside_mask = labels == 0

        inside_points = points[inside_mask]
        outside_points = points[outside_mask]

        n_inside = len(inside_points)
        n_outside = len(outside_points)

        # Determine how many to sample from each class
        n_total = self.points_per_batch
        n_inside_target = int(n_total * self.balance_ratio)
        n_outside_target = n_total - n_inside_target

        # Sample with replacement if not enough points
        if n_inside == 0:
            # No inside points! Use all outside
            sampled_outside = outside_points[np.random.choice(n_outside, n_total, replace=True)]
            sampled_points = sampled_outside
            sampled_labels = np.zeros(n_total, dtype=np.float32)
        else:
            # Sample inside
            if n_inside < n_inside_target:
                sampled_inside = inside_points[np.random.choice(n_inside, n_inside_target, replace=True)]
            else:
                sampled_inside = inside_points[np.random.choice(n_inside, n_inside_target, replace=False)]

            # Sample outside
            if n_outside < n_outside_target:
                sampled_outside = outside_points[np.random.choice(n_outside, n_outside_target, replace=True)]
            else:
                sampled_outside = outside_points[np.random.choice(n_outside, n_outside_target, replace=False)]

            sampled_points = np.concatenate([sampled_inside, sampled_outside], axis=0)
            sampled_labels = np.concatenate([
                np.ones(n_inside_target, dtype=np.float32),
                np.zeros(n_outside_target, dtype=np.float32)
            ], axis=0)

        # Shuffle
        shuffle_idx = np.random.permutation(len(sampled_points))
        sampled_points = sampled_points[shuffle_idx]
        sampled_labels = sampled_labels[shuffle_idx]

        return (
            torch.tensor(shape_id, dtype=torch.long),
            torch.from_numpy(sampled_points).float(),
            torch.from_numpy(sampled_labels).float(),
        )