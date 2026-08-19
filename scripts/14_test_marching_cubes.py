"""Test marching cubes conversion on a shape."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
import numpy as np
import trimesh
import matplotlib.pyplot as plt
from shape_gen.networks.occupancy_network import OccupancyAutoDecoder
from shape_gen.rendering.grid_evaluator import evaluate_occupancy_grid
from shape_gen.rendering.marching_cubes_converter import (
    occupancy_grid_to_mesh,
    save_mesh_to_glb,
)
from shape_gen.db.session import get_session
from shape_gen.db.models import LatentShapeCode


def main():
    print("🚀 TESTING MARCHING CUBES")
    print("=" * 70)

    # Load occupancy model
    print("📁 Loading occupancy model...")
    checkpoint = torch.load('checkpoints/best_model_balanced.pt', map_location='cpu')

    model = OccupancyAutoDecoder(
        latent_dim=256,
        hidden_dim=512,
        num_frequencies=6,
        num_layers=6,
        skip_connection_at=3,
    )
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    print("✅ Model loaded")

    # Get a latent code
    with get_session() as session:
        code = session.query(LatentShapeCode).first()
        if not code:
            print("❌ No latent code found!")
            return
        latent = torch.tensor(code.latent_vector)
        print(f"✅ Using shape_id={code.shape_id}")

    # Evaluate grid at low resolution
    print("\n📊 Evaluating occupancy grid...")
    occupancy_grid, axis = evaluate_occupancy_grid(
        occupancy_model=model,
        shape_latent=latent,
        resolution=32,
        batch_size=4096,
        device="cpu",
        verbose=True,
    )

    # Convert to mesh
    print("\n🔧 Converting to mesh...")
    mesh = occupancy_grid_to_mesh(
        occupancy_grid=occupancy_grid,
        grid_extent=2.0,
        iso_level=0.5,
        cleanup=True,
    )

    print(f"\n📊 Mesh Statistics:")
    print(f"  Vertices: {len(mesh.vertices)}")
    print(f"  Faces: {len(mesh.faces)}")
    print(f"  Volume: {mesh.volume:.4f}" if mesh.volume else "  Volume: N/A")
    print(f"  Is watertight: {mesh.is_watertight}")

    # Save as GLB
    output_path = Path("web/static/meshes") / "test_mesh.glb"
    save_mesh_to_glb(mesh, output_path)

    # Show mesh preview (using trimesh viewer)
    print("\n📊 Opening mesh viewer (close to continue)...")
    mesh.show()

    print("\n✅ Marching cubes test complete!")


if __name__ == "__main__":
    main()