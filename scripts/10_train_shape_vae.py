"""Train VAE on latent codes."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

from shape_gen.networks.shape_latent_vae import ShapeLatentVAE
from shape_gen.training.vae_trainer import VAETrainer
from shape_gen.db.session import get_session
from shape_gen.db.shape_repository import ShapeRepository


def main():
    print("🚀 TRAINING VAE ON LATENT CODES")
    print("=" * 70)

    # ===== KONFIGURASI =====
    SHAPE_LATENT_DIM = 256  # Dari checkpoint
    VAE_LATENT_DIM = 32
    HIDDEN_DIM = 256
    BATCH_SIZE = 16
    EPOCHS = 300
    LEARNING_RATE = 1e-3
    BETA = 0.5
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Device: {DEVICE}")
    print(f"Shape latent dim: {SHAPE_LATENT_DIM}")
    print(f"VAE latent dim: {VAE_LATENT_DIM}")
    print(f"Epochs: {EPOCHS}")
    print(f"Beta: {BETA}")
    print("=" * 70)

    # ===== LOAD LATENT CODES =====
    print("\n📊 Loading latent codes from database...")

    with get_session() as session:
        repo = ShapeRepository(session)
        from shape_gen.db.models import LatentShapeCode
        codes = session.query(LatentShapeCode).all()

        if not codes:
            print("❌ No latent codes found!")
            return

        latent_vectors = [code.latent_vector for code in codes]
        shape_ids = [code.shape_id for code in codes]

    latent_tensor = torch.tensor(latent_vectors, dtype=torch.float32)
    print(f"✅ Loaded {len(latent_vectors)} latent codes")
    print(f"   Dimension: {latent_tensor.shape[1]}")

    # ===== SPLIT TRAIN/VAL =====
    n_samples = len(latent_tensor)
    np.random.seed(42)
    indices = np.random.permutation(n_samples)
    split_idx = int(n_samples * 0.8)

    train_data = latent_tensor[indices[:split_idx]]
    val_data = latent_tensor[indices[split_idx:]]

    print(f"📚 Train: {len(train_data)}")
    print(f"📖 Val: {len(val_data)}")

    # ===== DATASETS =====
    train_dataset = TensorDataset(train_data)
    val_dataset = TensorDataset(val_data)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # ===== MODEL =====
    model = ShapeLatentVAE(
        shape_latent_dim=SHAPE_LATENT_DIM,
        vae_latent_dim=VAE_LATENT_DIM,
        hidden_dim=HIDDEN_DIM,
    )

    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")

    # ===== TRAINER =====
    trainer = VAETrainer(
        model=model,
        device=DEVICE,
        learning_rate=LEARNING_RATE,
        beta=BETA,
    )

    # ===== TRAINING =====
    print("\n🏋️ Training VAE...")

    train_losses = []
    val_losses = []
    best_val_loss = float('inf')

    for epoch in tqdm(range(EPOCHS), desc="Epochs"):
        train_metrics = trainer.train_one_epoch(train_loader)
        val_metrics = trainer.validate(val_loader)

        train_losses.append(train_metrics['loss'])
        val_losses.append(val_metrics['loss'])

        if val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            torch.save({
                'model_state': model.state_dict(),
                'shape_latent_dim': SHAPE_LATENT_DIM,
                'vae_latent_dim': VAE_LATENT_DIM,
            }, 'checkpoints/vae_best.pt')

        if (epoch + 1) % 50 == 0:
            print(
                f"\n  Epoch {epoch + 1}: loss={train_metrics['loss']:.4f}, recon={train_metrics['recon_loss']:.4f}, kl={train_metrics['kl_loss']:.4f}")

    # ===== FINAL =====
    print("\n" + "=" * 70)
    print("📊 VAE TRAINING RESULTS")
    print("=" * 70)
    print(f"  Best val loss: {best_val_loss:.4f}")
    print(f"  Final train loss: {train_losses[-1]:.4f}")
    print("=" * 70)
    print("✅ VAE training complete!")

    # Plot
    plt.figure(figsize=(12, 5))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('VAE Training')
    plt.legend()
    plt.grid(True)
    plt.savefig('checkpoints/vae_training_curve.png')
    print("📊 Plot saved to: checkpoints/vae_training_curve.png")

    # Test generation
    print("\n🧪 Testing VAE generation...")
    model.eval()
    with torch.no_grad():
        z = torch.randn(5, VAE_LATENT_DIM, device=DEVICE)
        generated = model.decode(z)
        print(f"  Generated {len(generated)} samples")
        print(f"  Shape: {generated.shape}")
        print(f"  Mean: {generated.mean().item():.4f}")
        print(f"  Std: {generated.std().item():.4f}")

    print("\n✅ VAE ready for shape generation!")


if __name__ == "__main__":
    main()