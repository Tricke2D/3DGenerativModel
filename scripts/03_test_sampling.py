"""Test point sampling and visualization."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import trimesh
import numpy as np
from shape_gen.data.point_sampler import build_sampling_batch
from shape_gen.data.occupancy_labeler import label_occupancy
from shape_gen.data.mesh_loader import load_and_normalize_mesh
from shape_gen.utils.visualization import plot_occupancy_points, plot_slice


def main():
    # Load one sample mesh
    mesh_path = Path("data/normalized/chair/test/chair_0890.off")
    if not mesh_path.exists():
        print(f"Mesh not found: {mesh_path}")
        return

    print(f"Loading mesh: {mesh_path}")
    mesh = load_and_normalize_mesh(mesh_path)
    print(f"Mesh vertices: {len(mesh.vertices)}")
    print(f"Is watertight: {mesh.is_watertight}")

    # Sample points
    print("\nSampling points...")
    points = build_sampling_batch(mesh, total_points=50_000)
    print(f"Sampled {len(points)} points")

    # Label occupancy
    print("Labeling occupancy...")
    labels = label_occupancy(mesh, points)
    inside_count = np.sum(labels == 1)
    outside_count = np.sum(labels == 0)
    print(f"INSIDE: {inside_count} ({inside_count / len(labels) * 100:.1f}%)")
    print(f"OUTSIDE: {outside_count} ({outside_count / len(labels) * 100:.1f}%)")

    # Visualize
    print("\nShowing 3D visualization...")
    plot_occupancy_points(points, labels, title=f"Occupancy - {mesh_path.name}")

    print("\nShowing slice at z=0...")
    plot_slice(points, labels, z_value=0.0, title=f"Occupancy Slice - {mesh_path.name}")

    print("\n✅ Sampling test complete!")


if __name__ == "__main__":
    main()