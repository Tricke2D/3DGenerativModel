"""Rendering utilities for 3D shape generation."""
from shape_gen.rendering.grid_evaluator import evaluate_occupancy_grid, build_evaluation_grid
from shape_gen.rendering.marching_cubes_converter import (
    occupancy_grid_to_mesh,
    cleanup_generated_mesh,
    save_mesh_to_glb,
)
from shape_gen.rendering.shape_generation_pipeline import generate_mesh_from_latent

__all__ = [
    "evaluate_occupancy_grid",
    "build_evaluation_grid",
    "occupancy_grid_to_mesh",
    "cleanup_generated_mesh",
    "save_mesh_to_glb",
    "generate_mesh_from_latent",
]
