"""Generate shapes from checkpoint."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
import numpy as np
from shape_gen.networks.occupancy_network import OccupancyAutoDecoder
from shape_gen.rendering.shape_generation_pipeline import generate_mesh_from_latent


def main():
    print("🚀 GENERATING SHAPES FROM CHECKPOINT")
    print("=" * 70)

    # ===== LOAD CHECKPOINT =====
    print("📁 Loading checkpoint...")
    checkpoint_path = Path("checkpoints/best_model_balanced.pt")
    if not checkpoint_path.exists():
        checkpoint_path = Path("checkpoints/best_model.pt")
    if not checkpoint_path.exists():
        print("❌ No checkpoint found!")
        return

    print(f"📁 Using: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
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

    # Get latent codes
    if 'latent_state' in checkpoint:
        latent_weights = checkpoint['latent_state']['weight']
        n_latents = latent_weights.shape[0]
        latent_dim = latent_weights.shape[1]
        print(f"✅ Found {n_latents} latent codes (dim={latent_dim})")

        print("\n🎨 Generating new shapes...")
        with torch.no_grad():
            n_samples = 3
            shape_latents = []

            for i in range(n_samples):
                idx1 = torch.randint(0, n_latents, (1,))
                idx2 = torch.randint(0, n_latents, (1,))

                latent1 = latent_weights[idx1].squeeze(0)
                latent2 = latent_weights[idx2].squeeze(0)

                alpha = torch.rand(1) * 0.7 + 0.15
                latent = alpha * latent1 + (1 - alpha) * latent2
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
        print(f"\n  Shape {i+1}:")
        output_path, elapsed_ms = generate_mesh_from_latent(
            occupancy_model=occ_model,
            shape_latent=latent,
            output_filename=f"generated_{i}.glb",
            resolution=48,
            device="cpu",
            verbose=True,
        )
        print(f"  ✅ Generated in {elapsed_ms}ms")

    print("\n" + "=" * 70)
    print("✅ Generation complete!")
    print("📁 Files: web/static/meshes/generated_*.glb")


if __name__ == "__main__":
    main()