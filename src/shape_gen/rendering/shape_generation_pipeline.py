"""End-to-end pipeline: latent code -> mesh -> file."""
import time
import torch
import numpy as np
from pathlib import Path
import trimesh

from shape_gen.rendering.grid_evaluator import evaluate_occupancy_grid
from shape_gen.rendering.marching_cubes_converter import (
    occupancy_grid_to_mesh,
    save_mesh_to_glb,
)

MESH_OUTPUT_DIR = Path("web/static/meshes")


def generate_mesh_from_latent(
        occupancy_model,
        shape_latent: torch.Tensor,
        output_filename: str = "generated.glb",
        resolution: int = 48,
        device: str = "cpu",
        verbose: bool = True,
) -> tuple[Path, int]:
    """
    End-to-end pipeline: latent -> grid -> mesh -> GLB file.

    Args:
        occupancy_model: Trained occupancy network
        shape_latent: (latent_dim,) latent code
        output_filename: Name of output GLB file
        resolution: Grid resolution
        device: Device to run on
        verbose: Print progress

    Returns:
        (output_path, generation_time_ms)
    """
    start_time = time.perf_counter()

    if verbose:
        print(f"🎨 Generating mesh from latent code...")
        print(f"  Resolution: {resolution}³")

    # Step 1: Evaluate occupancy grid
    occupancy_grid, axis = evaluate_occupancy_grid(
        occupancy_model=occupancy_model,
        shape_latent=shape_latent,
        resolution=resolution,
        device=device,
        verbose=verbose,
    )

    # Step 2: Marching cubes
    if verbose:
        print("🔧 Converting to mesh...")
    mesh = occupancy_grid_to_mesh(
        occupancy_grid=occupancy_grid,
        grid_extent=2.0,
        iso_level=0.5,
        cleanup=True,
    )

    # Step 3: Save as GLB
    MESH_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = MESH_OUTPUT_DIR / output_filename
    save_mesh_to_glb(mesh, output_path)

    # Also save as PLY for inspection
    ply_path = output_path.with_suffix('.ply')
    mesh.export(ply_path, file_type='ply')

    elapsed_ms = int((time.perf_counter() - start_time) * 1000)

    if verbose:
        print(f"  ✅ Generated in {elapsed_ms}ms")
        print(f"  Vertices: {len(mesh.vertices)}")
        print(f"  Faces: {len(mesh.faces)}")
        print(f"  💾 Saved to: {output_path}")

    return output_path, elapsed_ms