"""Overfit single shape - Fixed version."""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

from shape_gen.networks.occupancy_network import OccupancyAutoDecoder


def run_overfit_single_shape(
        cache_dir: Path,
        shape_id: int,
        latent_dim: int = 128,
        hidden_dim: int = 512,
        num_frequencies: int = 6,
        points_per_batch: int = 8192,
        epochs: int = 1000,
        learning_rate: float = 1e-3,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    """Overfit a single shape."""
    print("=" * 70)
    print("🧪 OVERFIT SINGLE SHAPE (FIXED)")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Shape ID: {shape_id}")
    print(f"Points per batch: {points_per_batch}")
    print(f"Epochs: {epochs}")
    print("=" * 70)

    # Load cache file
    cache_file = cache_dir / f"shape_{shape_id}_occupancy.npz"
    if not cache_file.exists():
        print(f"❌ Cache file not found: {cache_file}")
        return None, None, None, None

    data = np.load(cache_file)
    all_points = data["points"]
    all_labels = data["labels"]

    print(f"\n📁 Data loaded:")
    print(f"  Total points: {len(all_points)}")
    print(f"  INSIDE: {(all_labels == 1).sum()} ({(all_labels == 1).sum() / len(all_labels) * 100:.1f}%)")
    print(f"  OUTSIDE: {(all_labels == 0).sum()} ({(all_labels == 0).sum() / len(all_labels) * 100:.1f}%)")

    # Create dataset
    dataset = TensorDataset(
        torch.from_numpy(all_points).float(),
        torch.from_numpy(all_labels).float().unsqueeze(-1),
    )
    dataloader = DataLoader(dataset, batch_size=points_per_batch, shuffle=True)

    # Create model
    model = OccupancyAutoDecoder(
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        num_frequencies=num_frequencies,
        num_layers=8,
    ).to(device)

    print(f"\nModel parameters: {model.count_parameters():,}")

    # Single latent code
    latent_code = nn.Parameter(torch.randn(1, latent_dim, device=device) * 0.01)

    optimizer = optim.Adam(
        list(model.parameters()) + [latent_code],
        lr=learning_rate,
    )
    loss_fn = nn.BCEWithLogitsLoss()

    # Training
    print("\n🏋️ Training on single shape...")
    model.train()

    losses = []
    accuracies = []
    best_acc = 0.0

    for epoch in tqdm(range(epochs), desc="Epochs"):
        total_loss = 0.0
        total_acc = 0.0
        num_batches = 0

        for points, labels in dataloader:
            points = points.to(device)
            labels = labels.to(device)

            # ===== FIX: Add batch dimension =====
            # points: (N, 3) -> (1, N, 3)
            # latent_code: (1, D) -> (1, D)
            points_batch = points.unsqueeze(0)  # (1, N, 3)
            z = latent_code  # (1, D)

            logits = model(points_batch, z)  # (1, N, 1)
            logits = logits.squeeze(0).squeeze(-1)  # (1, N, 1) -> (N,)
            loss = loss_fn(logits, labels.squeeze(-1)) + 1e-4 * z.pow(2).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            pred = (torch.sigmoid(logits) > 0.5).float()
            acc = (pred == labels.squeeze(-1)).float().mean().item()

            total_loss += loss.item()
            total_acc += acc
            num_batches += 1

        avg_loss = total_loss / num_batches
        avg_acc = total_acc / num_batches
        losses.append(avg_loss)
        accuracies.append(avg_acc)

        if avg_acc > best_acc:
            best_acc = avg_acc

        if (epoch + 1) % 100 == 0:
            print(f"  Epoch {epoch + 1:4d}: loss={avg_loss:.4f}, acc={avg_acc:.4f}")

    # Final evaluation on all points
    print("\n" + "=" * 70)
    print("📊 FINAL RESULTS")
    print("=" * 70)

    model.eval()
    with torch.no_grad():
        all_points_t = torch.from_numpy(all_points).float().to(device)
        z = latent_code  # (1, D)
        logits = model(all_points_t.unsqueeze(0), z).squeeze(-1)  # (N,)
        pred = (torch.sigmoid(logits) > 0.5).float().cpu().numpy()

        final_acc = (pred.flatten() == all_labels).mean()

        print(f"\n  🏆 Best Accuracy: {best_acc:.4f} ({best_acc * 100:.2f}%)")
        print(f"  📈 Final Accuracy: {final_acc:.4f} ({final_acc * 100:.2f}%)")
        print(f"  📉 Final Loss: {losses[-1]:.4f}")

        if final_acc > 0.95:
            print("\n✅ SINGLE SHAPE OVERFIT SUCCESSFUL!")
            print("   Network can learn a single shape.")
            print("   Problem is in multi-shape training setup.")
        elif final_acc > 0.90:
            print("\n⚠️ SINGLE SHAPE OVERFIT PARTIAL (90-95%)")
            print("   May need more epochs or tuning.")
        else:
            print("\n❌ SINGLE SHAPE OVERFIT FAILED!")
            print("   The network cannot even learn one shape.")
            print("   Likely issues: corrupted cache or model architecture.")

    # Save plot
    plot_path = Path("checkpoints") / f"overfit_single_shape_{shape_id}.png"
    plot_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(losses)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Loss')
    ax1.grid(True)

    ax2.plot(accuracies)
    ax2.axhline(y=0.95, color='r', linestyle='--', label='95%')
    ax2.axhline(y=0.90, color='orange', linestyle='--', label='90%')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Training Accuracy')
    ax2.legend()
    ax2.grid(True)
    ax2.set_ylim(0, 1.05)

    plt.tight_layout()
    plt.savefig(plot_path)
    print(f"📊 Plot saved to: {plot_path}")

    return model, latent_code, losses, accuracies


def test_single_shape():
    """Test overfit on single shape."""
    cache_dir = Path("data/cache")

    from shape_gen.db.session import get_session
    from shape_gen.db.shape_repository import ShapeRepository

    with get_session() as session:
        repo = ShapeRepository(session)
        all_ids = repo.get_all_shape_ids()
        shape_id = all_ids[0] if all_ids else None

    if not shape_id:
        print("❌ No shapes found!")
        return

    print(f"Testing on shape: {shape_id}")

    run_overfit_single_shape(
        cache_dir=cache_dir,
        shape_id=shape_id,
        epochs=1000,
        points_per_batch=4096,
        latent_dim=128,
        hidden_dim=512,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )


if __name__ == "__main__":
    test_single_shape()