"""Sample points for all meshes and persist to database + cache."""
import sys
from pathlib import Path
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import trimesh
from shape_gen.data.mesh_loader import load_and_normalize_mesh
from shape_gen.data.point_sampler import build_sampling_batch
from shape_gen.data.occupancy_labeler import label_occupancy
from shape_gen.db.session import get_session
from shape_gen.db.shape_repository import ShapeRepository
from shape_gen.db.sampled_point_repository import SampledPointRepository

# Konfigurasi
NORMALIZED_DIR = Path("data/normalized")
CACHE_DIR = Path("data/cache")
CATEGORIES = ["chair", "car"]
TOTAL_POINTS_PER_SHAPE = 50_000  # Reduced from 100k for faster processing
STRATEGY = "uniform_near_surface"


def process_shape(shape_id: int, mesh_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load, sample, and label points for a single shape."""
    mesh = load_and_normalize_mesh(mesh_path)
    points = build_sampling_batch(mesh, total_points=TOTAL_POINTS_PER_SHAPE)
    labels = label_occupancy(mesh, points)
    return points, labels


def main():
    print("🚀 Starting point sampling and persistence pipeline...")
    print(f"📁 Normalized mesh directory: {NORMALIZED_DIR}")
    print(f"📁 Cache directory: {CACHE_DIR}")
    print(f"📁 Points per shape: {TOTAL_POINTS_PER_SHAPE}")

    # Create cache directory
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    with get_session() as session:
        repo = ShapeRepository(session)
        point_repo = SampledPointRepository(session)

        # Get all shape IDs
        all_shape_ids = repo.get_all_shape_ids()
        print(f"\n📊 Total shapes to process: {len(all_shape_ids)}")

        for idx, shape_id in enumerate(tqdm(all_shape_ids, desc="Processing shapes")):
            try:
                # Get shape data
                shape = repo.get_shape_by_id(shape_id)
                if not shape:
                    continue

                mesh_path = Path(shape.mesh_file_path)
                if not mesh_path.exists():
                    print(f"  ⚠️ Mesh not found: {mesh_path}")
                    continue

                # Sample and label points
                points, labels = process_shape(shape_id, mesh_path)

                # Save to cache (.npz)
                cache_file = CACHE_DIR / f"shape_{shape_id}_occupancy.npz"
                np.savez_compressed(cache_file, points=points, labels=labels)

                # Insert to database (sample subset to save space)
                # Store only 10% of points in DB for auditing
                db_size = min(5000, len(points))
                db_indices = np.random.choice(len(points), db_size, replace=False)
                db_points = points[db_indices]
                db_labels = labels[db_indices]

                point_repo.bulk_insert_points(
                    shape_id=shape_id,
                    points=db_points,
                    labels=db_labels,
                    strategy=STRATEGY,
                )

            except Exception as e:
                print(f"  ❌ Error processing shape {shape_id}: {e}")
                session.rollback()
                continue

        print("\n✅ Sampling and persistence complete!")


if __name__ == "__main__":
    main()