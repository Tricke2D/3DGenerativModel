"""PyTorch Dataset for occupancy training."""
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path


class ShapeOccupancyDataset(Dataset):
    """
    Dataset for occupancy training.

    Each item = one shape, returns (shape_id, points, labels).
    Points are subsampled randomly each epoch for regularization.
    """

    def __init__(
            self,
            cache_dir: Path,
            shape_ids: list[int],
            points_per_batch: int = 4096,
            cache_suffix: str = "_occupancy",
    ):
        """
        Args:
            cache_dir: Directory containing .npz cache files
            shape_ids: List of shape IDs to include
            points_per_batch: Number of points per batch
            cache_suffix: Suffix for cache files
        """
        self.cache_dir = Path(cache_dir)
        self.shape_ids = shape_ids
        self.points_per_batch = points_per_batch
        self.cache_suffix = cache_suffix

    def __len__(self) -> int:
        return len(self.shape_ids)

    def __getitem__(self, idx: int):
        shape_id = self.shape_ids[idx]
        cache_file = self.cache_dir / f"shape_{shape_id}{self.cache_suffix}.npz"

        if not cache_file.exists():
            raise FileNotFoundError(f"Cache file not found: {cache_file}")

        cached = np.load(cache_file)
        points = cached["points"]
        labels = cached["labels"]

        # Subsample randomly for each epoch
        sample_idx = np.random.choice(len(points), self.points_per_batch, replace=False)

        return (
            torch.tensor(shape_id, dtype=torch.long),
            torch.from_numpy(points[sample_idx]).float(),
            torch.from_numpy(labels[sample_idx]).float(),
        )