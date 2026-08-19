"""Generate shapes using improved checkpoint directly."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
import numpy as np
from shape_gen.networks.occupancy_network import OccupancyAutoDecoder
from shape_gen.rendering.shape_generation_pipeline import generate_mesh_from_latent


def main():
    print("🚀 GENERATING SHAPES FROM IMPROVED CHECKPOINT")
    print("=" * 70)

    # ===== LOAD IMPROVED CHECKPOINT =====
    print("📁 Loading improved checkpoint...")
    checkpoint = torch.load('checkpoints/improved/best_model_improved.pt', map_location='cpu')
    print("Keys:", list(checkpoint.keys()))

    # Load occupancy model
    occ_model = OccupancyAutoDecoder(
        latent_dim=256,
        hidden_dim=512,
        num_frequencies=6,
        num_layers=6,
        skip_connection_at=3,
    )
    occ_model.load_state_dict(checkpoint['model_state'])
    occ_model.eval()
    print("✅ Occupancy model loaded")

    # Get latent codes from checkpoint
    if 'latent_state' in checkpoint:
        latent_weights = checkpoint['latent_state']['weight']
        n_latents = latent_weights.shape[0]
        latent_dim = latent_weights.shape[1]
        print(f"✅ Found {n_latents} latent codes (dim={latent_dim})")

        # Generate new shapes by interpolating between random latent codes
        print("\n🎨 Generating new shapes from latent space...")
        with torch.no_grad():
            n_samples = 3
            shape_latents = []

            for i in range(n_samples):
                # Pick two random latent codes and interpolate
                idx1 = torch.randint(0, n_latents, (1,))
                idx2 = torch.randint(0, n_latents, (1,))

                latent1 = latent_weights[idx1].squeeze(0)
                latent2 = latent_weights[idx2].squeeze(0)

                # Random interpolation factor
                alpha = torch.rand(1) * 0.8 + 0.1  # 0.1 - 0.9
                latent = alpha * latent1 + (1 - alpha) * latent2

                # Add small noise for variation
                noise = torch.randn_like(latent) * 0.05
                latent = latent + noise

                shape_latents.append(latent)

            shape_latents = torch.stack(shape_latents)

            print(f"  Generated {n_samples} shape latents")
            print(f"  Shape: {shape_latents.shape}")
            print(f"  Mean: {shape_latents.mean().item():.4f}")
            print(f"  Std: {shape_latents.std().item():.4f}")

    # Generate meshes
    print("\n🔧 Generating meshes...")

    for i, latent in enumerate(shape_latents):
        print(f"\n  Shape {i + 1}:")
        output_path, elapsed_ms = generate_mesh_from_latent(
            occupancy_model=occ_model,
            shape_latent=latent,
            output_filename=f"generated_improved_{i}.glb",
            resolution=48,
            device="cpu",
            verbose=True,
        )
        print(f"  ✅ Generated in {elapsed_ms}ms")

    print("\n" + "=" * 70)
    print("✅ Generation complete!")
    print("📁 Files saved in: web/static/meshes/")


if __name__ == "__main__":
    main()