"""Balanced occupancy dataset with improved sampling."""
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
from shape_gen.data.balanced_sampler import balance_occupancy_points, get_class_weights


class BalancedOccupancyDatasetV2(Dataset):
    """
    Improved balanced occupancy dataset.
    """

    def __init__(
            self,
            cache_dir: Path,
            shape_ids: list[int],
            points_per_batch: int = 4096,
            balance_ratio: float = 0.5,
            use_class_weights: bool = True,
            cache_suffix: str = "_occupancy",
    ):
        self.cache_dir = Path(cache_dir)
        self.shape_ids = shape_ids
        self.points_per_batch = points_per_batch
        self.balance_ratio = balance_ratio
        self.use_class_weights = use_class_weights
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

        # Balance the data
        balanced_points, balanced_labels = balance_occupancy_points(
            points=points,
            labels=labels,
            target_ratio=self.balance_ratio,
            n_total=self.points_per_batch,
        )

        # Get class weights if needed
        if self.use_class_weights:
            weights = get_class_weights(balanced_labels)
        else:
            weights = np.ones(len(balanced_labels), dtype=np.float32)

        return (
            torch.tensor(shape_id, dtype=torch.long),
            torch.from_numpy(balanced_points).float(),
            torch.from_numpy(balanced_labels).float(),
            torch.from_numpy(weights).float(),
        )