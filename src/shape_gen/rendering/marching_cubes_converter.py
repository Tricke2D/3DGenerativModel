"""Convert occupancy grid to mesh using marching cubes."""
import numpy as np
import trimesh
from skimage.measure import marching_cubes
from pathlib import Path


def occupancy_grid_to_mesh(
        occupancy_grid: np.ndarray,
        grid_extent: float = 2.0,
        iso_level: float = 0.5,
        cleanup: bool = True,
) -> trimesh.Trimesh:
    """
    Convert occupancy grid to mesh using marching cubes.

    Args:
        occupancy_grid: (R, R, R) occupancy values [0,1]
        grid_extent: Extent of the grid (default 2.0 for [-1,1]^3)
        iso_level: Threshold for surface extraction (default 0.5)
        cleanup: Remove small disconnected components

    Returns:
        trimesh.Trimesh object
    """
    resolution = occupancy_grid.shape[0]
    spacing = grid_extent / (resolution - 1)

    print(f"🔧 Marching cubes: {resolution}³ grid, iso_level={iso_level}")

    try:
        vertices, faces, normals, _ = marching_cubes(
            occupancy_grid,
            level=iso_level,
            spacing=(spacing,) * 3,
        )

        # Shift vertices back to [-1, 1]^3
        vertices -= grid_extent / 2.0

        mesh = trimesh.Trimesh(
            vertices=vertices,
            faces=faces,
            vertex_normals=normals,
            process=True,
        )

        print(f"  Raw mesh: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")

        if cleanup:
            mesh = cleanup_generated_mesh(mesh)
            print(f"  Cleaned: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")

        return mesh

    except Exception as e:
        print(f"  ❌ Marching cubes failed: {e}")
        # Return empty mesh
        return trimesh.Trimesh()


def cleanup_generated_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """
    Clean up mesh by removing small disconnected components.
    Keep only the largest connected component.
    """
    if len(mesh.vertices) == 0:
        return mesh

    # Split into connected components
    components = mesh.split(only_watertight=False)

    if len(components) <= 1:
        return mesh

    # Keep largest component
    largest = max(components, key=lambda m: len(m.vertices))

    # Fix normals
    largest.fix_normals()

    return largest


def save_mesh_to_glb(mesh: trimesh.Trimesh, output_path: Path) -> None:
    """Save mesh as .glb file for Three.js viewer."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Ensure extension is .glb
    if output_path.suffix.lower() != '.glb':
        output_path = output_path.with_suffix('.glb')

    mesh.export(output_path, file_type='glb')
    print(f"  💾 Saved to: {output_path}")