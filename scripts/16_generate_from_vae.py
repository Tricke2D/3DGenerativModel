"""Generate new shapes from VAE prior - FIXED."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
import numpy as np
from shape_gen.networks.occupancy_network import OccupancyAutoDecoder
from shape_gen.networks.shape_latent_vae_match import ShapeLatentVAEMatch
from shape_gen.rendering.shape_generation_pipeline import generate_mesh_from_latent


def main():
    print("🚀 GENERATING NEW SHAPES FROM VAE (FIXED)")
    print("=" * 70)

    # Load occupancy network
    print("📁 Loading occupancy model...")
    occ_checkpoint = torch.load('checkpoints/best_model_balanced.pt', map_location='cpu')

    occ_model = OccupancyAutoDecoder(
        latent_dim=256,
        hidden_dim=512,
        num_frequencies=6,
        num_layers=6,
        skip_connection_at=3,
    )
    occ_model.load_state_dict(occ_checkpoint['model_state'])
    occ_model.eval()
    print("✅ Occupancy model loaded")

    # ===== LOAD VAE DENGAN ARCHITECTURE YANG BENAR =====
    print("📁 Loading VAE...")
    vae_checkpoint = torch.load('checkpoints/vae_improved.pt', map_location='cpu')

    # Architecture from checkpoint: hidden_dim=256
    vae = ShapeLatentVAEMatch(
        shape_latent_dim=256,
        vae_latent_dim=64,
        hidden_dim=512,
    )
    vae.load_state_dict(vae_checkpoint['model_state'])
    vae.eval()
    print("✅ VAE loaded")

    # Get mean/std for denormalization
    mean = vae_checkpoint.get('mean', torch.zeros(256))
    std = vae_checkpoint.get('std', torch.ones(256))

    # Sample from VAE prior
    print("\n🎨 Sampling new shape latents from VAE...")
    with torch.no_grad():
        n_samples = 3
        z = torch.randn(n_samples, 64)
        shape_latents = vae.decode(z)

        # Denormalize if needed
        shape_latents = shape_latents * std + mean

        print(f"  Generated {n_samples} shape latents")
        print(f"  Shape: {shape_latents.shape}")
        print(f"  Mean: {shape_latents.mean().item():.4f}")
        print(f"  Std: {shape_latents.std().item():.4f}")

    # Generate meshes
    print("\n🔧 Generating meshes...")

    for i, latent in enumerate(shape_latents):
        print(f"\n  Shape {i+1}:")
        output_path, elapsed_ms = generate_mesh_from_latent(
            occupancy_model=occ_model,
            shape_latent=latent,
            output_filename=f"generated_vae_{i}.glb",
            resolution=48,
            device="cpu",
            verbose=True,
        )
        print(f"  ✅ Generated in {elapsed_ms}ms")

    print("\n" + "=" * 70)
    print("✅ Generation complete!")
    print("📁 Files saved in: web/static/meshes/")


if __name__ == "__main__":
    main()# Ganti import
from shape_gen.networks.shape_latent_vae_match import ShapeLatentVAEMatch

# Ganti bagian VAE
vae = ShapeLatentVAEMatch(
    shape_latent_dim=256,
    vae_latent_dim=64,
    hidden_dim=512,
)