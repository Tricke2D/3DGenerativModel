"""Improved VAE training with better architecture."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

from shape_gen.db.session import get_session
from shape_gen.db.models import LatentShapeCode


# =============================================
# IMPROVED VAE WITH LARGER ARCHITECTURE
# =============================================
class ImprovedShapeLatentVAE(nn.Module):
    """VAE dengan hidden dim lebih besar dan dropout."""

    def __init__(
            self,
            shape_latent_dim: int = 256,
            vae_latent_dim: int = 64,  # Lebih besar
            hidden_dim: int = 512,  # Lebih besar
            dropout_rate: float = 0.1,
    ):
        super().__init__()

        self.shape_latent_dim = shape_latent_dim
        self.vae_latent_dim = vae_latent_dim

        # Encoder (lebih dalam)
        self.encoder = nn.Sequential(
            nn.Linear(shape_latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
        )

        self.fc_mu = nn.Linear(hidden_dim // 2, vae_latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim // 2, vae_latent_dim)

        # Decoder (lebih dalam)
        self.decoder = nn.Sequential(
            nn.Linear(vae_latent_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, shape_latent_dim),
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar

    def sample(self, n_samples, device="cpu"):
        z = torch.randn(n_samples, self.vae_latent_dim, device=device)
        return self.decode(z)


def vae_loss(recon, x, mu, logvar, beta=1.0):
    """VAE loss dengan beta weighting."""
    # Reconstruction loss (MSE)
    recon_loss = F.mse_loss(recon, x, reduction='mean')

    # KL divergence (dengan annealing)
    kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

    return recon_loss + beta * kl_loss, recon_loss, kl_loss


def main():
    print("🚀 IMPROVED VAE TRAINING")
    print("=" * 70)

    # ===== KONFIGURASI =====
    SHAPE_LATENT_DIM = 256
    VAE_LATENT_DIM = 64  # Lebih besar
    HIDDEN_DIM = 512  # Lebih besar
    BATCH_SIZE = 32
    EPOCHS = 500
    LEARNING_RATE = 5e-4
    BETA = 2.0  # Beta-VAE (lebih tinggi untuk disentanglement)
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    KL_ANNEALING = True  # Warmup KL loss

    print(f"Device: {DEVICE}")
    print(f"VAE latent dim: {VAE_LATENT_DIM}")
    print(f"Hidden dim: {HIDDEN_DIM}")
    print(f"Epochs: {EPOCHS}")
    print(f"Beta: {BETA}")
    print(f"KL Annealing: {KL_ANNEALING}")
    print("=" * 70)

    # ===== LOAD LATENT CODES =====
    print("\n📊 Loading latent codes from database...")

    with get_session() as session:
        codes = session.query(LatentShapeCode).all()
        if not codes:
            print("❌ No latent codes found!")
            return

        latent_vectors = [code.latent_vector for code in codes]

    latent_tensor = torch.tensor(latent_vectors, dtype=torch.float32)
    print(f"✅ Loaded {len(latent_vectors)} latent codes")

    # ===== NORMALIZE =====
    mean = latent_tensor.mean(dim=0, keepdim=True)
    std = latent_tensor.std(dim=0, keepdim=True) + 1e-6
    latent_tensor = (latent_tensor - mean) / std
    print(f"✅ Normalized (mean={mean.mean().item():.4f}, std={std.mean().item():.4f})")

    # ===== SPLIT =====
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
    model = ImprovedShapeLatentVAE(
        shape_latent_dim=SHAPE_LATENT_DIM,
        vae_latent_dim=VAE_LATENT_DIM,
        hidden_dim=HIDDEN_DIM,
        dropout_rate=0.1,
    ).to(DEVICE)

    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")

    # ===== OPTIMIZER =====
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=30
    )

    # ===== TRAINING =====
    print("\n🏋️ Training VAE...")

    train_losses = []
    val_losses = []
    train_recons = []
    train_kls = []
    best_val_loss = float('inf')

    for epoch in tqdm(range(EPOCHS), desc="Epochs"):
        # KL annealing
        if KL_ANNEALING:
            beta_weight = min(1.0, epoch / 100) * BETA
        else:
            beta_weight = BETA

        # Train
        model.train()
        total_loss = 0.0
        total_recon = 0.0
        total_kl = 0.0
        n_batches = 0

        for batch in train_loader:
            x = batch[0].to(DEVICE)

            recon, mu, logvar = model(x)
            loss, recon_loss, kl_loss = vae_loss(recon, x, mu, logvar, beta=beta_weight)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            total_recon += recon_loss.item()
            total_kl += kl_loss.item()
            n_batches += 1

        avg_train_loss = total_loss / n_batches
        avg_train_recon = total_recon / n_batches
        avg_train_kl = total_kl / n_batches

        # Validation
        model.eval()
        total_val_loss = 0.0
        n_val_batches = 0

        with torch.no_grad():
            for batch in val_loader:
                x = batch[0].to(DEVICE)
                recon, mu, logvar = model(x)
                loss, _, _ = vae_loss(recon, x, mu, logvar, beta=beta_weight)
                total_val_loss += loss.item()
                n_val_batches += 1

        avg_val_loss = total_val_loss / n_val_batches

        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        train_recons.append(avg_train_recon)
        train_kls.append(avg_train_kl)

        # Save best
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({
                'model_state': model.state_dict(),
                'shape_latent_dim': SHAPE_LATENT_DIM,
                'vae_latent_dim': VAE_LATENT_DIM,
                'mean': mean,
                'std': std,
            }, 'checkpoints/vae_improved.pt')
            print(f"\n  💾 Saved (val_loss={avg_val_loss:.6f})")

        scheduler.step(avg_val_loss)

        if (epoch + 1) % 50 == 0:
            print(
                f"\n  Epoch {epoch + 1}: loss={avg_train_loss:.6f}, recon={avg_train_recon:.6f}, kl={avg_train_kl:.6f}")

    # ===== FINAL =====
    print("\n" + "=" * 70)
    print("📊 VAE TRAINING RESULTS")
    print("=" * 70)
    print(f"  Best val loss: {best_val_loss:.6f}")
    print(f"  Final train loss: {train_losses[-1]:.6f}")
    print(f"  Final recon loss: {train_recons[-1]:.6f}")
    print(f"  Final KL loss: {train_kls[-1]:.6f}")

    if train_kls[-1] > 0.01:
        print("  ✅ KL loss > 0 → VAE belajar distribusi!")
    else:
        print("  ⚠️ KL loss ≈ 0 → Posterior collapse masih terjadi")

    print("=" * 70)

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(train_losses, label='Train')
    axes[0].plot(val_losses, label='Val')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Total Loss')
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(train_recons, label='Recon Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].set_title('Reconstruction Loss')
    axes[1].grid(True)

    axes[2].plot(train_kls, label='KL Loss')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('Loss')
    axes[2].set_title('KL Divergence')
    axes[2].axhline(y=0.01, color='r', linestyle='--', label='Threshold')
    axes[2].legend()
    axes[2].grid(True)

    plt.tight_layout()
    plt.savefig('checkpoints/vae_improved_training.png')
    print("📊 Plot saved to: checkpoints/vae_improved_training.png")

    # ===== TEST GENERATION =====
    print("\n🧪 Testing VAE generation...")
    model.eval()
    with torch.no_grad():
        z = torch.randn(5, VAE_LATENT_DIM, device=DEVICE)
        generated = model.decode(z)
        print(f"  Generated {len(generated)} samples")
        print(f"  Shape: {generated.shape}")
        print(f"  Mean: {generated.mean().item():.4f}")
        print(f"  Std: {generated.std().item():.4f}")

    print("\n✅ VAE improved training complete!")


if __name__ == "__main__":
    main()