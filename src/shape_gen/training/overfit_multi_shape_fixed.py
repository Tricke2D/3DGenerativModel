"""Multi-shape overfit - Fixed version based on single-shape success."""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

from shape_gen.networks.occupancy_network import OccupancyAutoDecoder
from shape_gen.data.occupancy_dataset import ShapeOccupancyDataset


def run_overfit_multi_shape(
        cache_dir: Path,
        shape_ids: list[int],
        latent_dim: int = 128,
        hidden_dim: int = 512,
        num_frequencies: int = 6,
        points_per_batch: int = 4096,
        epochs: int = 500,
        learning_rate: float = 1e-3,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    """Overfit on multiple shapes."""
    print("=" * 70)
    print("🧪 OVERFIT MULTI-SHAPE (FIXED)")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Number of shapes: {len(shape_ids)}")
    print(f"Shape IDs: {shape_ids}")
    print(f"Points per batch: {points_per_batch}")
    print(f"Epochs: {epochs}")
    print("=" * 70)

    # Create dataset
    dataset = ShapeOccupancyDataset(
        cache_dir=cache_dir,
        shape_ids=shape_ids,
        points_per_batch=points_per_batch,
    )
    dataloader = DataLoader(dataset, batch_size=len(shape_ids), shuffle=True)

    # Create model
    model = OccupancyAutoDecoder(
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        num_frequencies=num_frequencies,
        num_layers=8,
    ).to(device)

    print(f"\nModel parameters: {model.count_parameters():,}")

    # Latent codes
    latent_codes = nn.Embedding(len(shape_ids), latent_dim).to(device)
    nn.init.normal_(latent_codes.weight, mean=0.0, std=0.01)

    optimizer = optim.Adam(
        list(model.parameters()) + list(latent_codes.parameters()),
        lr=learning_rate,
    )
    loss_fn = nn.BCEWithLogitsLoss()

    # Training
    print("\n🏋️ Training on multiple shapes...")
    model.train()

    losses = []
    accuracies = []
    best_acc = 0.0

    for epoch in tqdm(range(epochs), desc="Epochs"):
        total_loss = 0.0
        total_acc = 0.0
        num_batches = 0

        for shape_ids_batch, points, labels in dataloader:
            # points: (B, N, 3) where B = number of shapes
            # labels: (B, N)
            points = points.to(device)
            labels = labels.to(device)

            # Get latent codes for each shape
            batch_indices = torch.tensor(range(len(shape_ids_batch)), device=device)
            z = latent_codes(batch_indices)  # (B, latent_dim)

            # Forward pass
            logits = model(points, z)  # (B, N, 1)
            logits = logits.squeeze(-1)  # (B, N)

            # Loss
            loss = loss_fn(logits, labels) + 1e-4 * z.pow(2).mean()

            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Metrics
            pred = (torch.sigmoid(logits) > 0.5).float()
            acc = (pred == labels).float().mean().item()

            total_loss += loss.item()
            total_acc += acc
            num_batches += 1

        avg_loss = total_loss / num_batches
        avg_acc = total_acc / num_batches
        losses.append(avg_loss)
        accuracies.append(avg_acc)

        if avg_acc > best_acc:
            best_acc = avg_acc

        if (epoch + 1) % 50 == 0:
            print(f"  Epoch {epoch + 1:4d}: loss={avg_loss:.4f}, acc={avg_acc:.4f}")

    # Final evaluation
    print("\n" + "=" * 70)
    print("📊 FINAL RESULTS")
    print("=" * 70)

    model.eval()
    with torch.no_grad():
        all_preds = []
        all_labels_list = []

        for _, points, labels in dataloader:
            points = points.to(device)
            labels = labels.to(device)
            batch_indices = torch.tensor(range(len(shape_ids)), device=device)
            z = latent_codes(batch_indices)
            logits = model(points, z).squeeze(-1)
            pred = (torch.sigmoid(logits) > 0.5).float()
            all_preds.append(pred.cpu())
            all_labels_list.append(labels.cpu())

        all_preds = torch.cat(all_preds)
        all_labels = torch.cat(all_labels_list)
        final_acc = (all_preds == all_labels).float().mean().item()

        # Per-shape accuracy
        print(f"\nPer-shape accuracy:")
        for i, shape_id in enumerate(shape_ids):
            # Get points for this shape
            mask = torch.zeros(len(all_labels), dtype=torch.bool)
            for j in range(len(shape_ids)):
                if j == i:
                    mask[j::len(shape_ids)] = True
            shape_acc = (all_preds[mask] == all_labels[mask]).float().mean().item()
            print(f"  Shape {shape_id}: {shape_acc:.4f} ({shape_acc * 100:.2f}%)")

        print(f"\n  🏆 Best Accuracy: {best_acc:.4f} ({best_acc * 100:.2f}%)")
        print(f"  📈 Final Accuracy: {final_acc:.4f} ({final_acc * 100:.2f}%)")
        print(f"  📉 Final Loss: {losses[-1]:.4f}")

        if final_acc > 0.95:
            print("\n✅ MULTI-SHAPE OVERFIT SUCCESSFUL!")
            print("   Ready for full training!")
        elif final_acc > 0.90:
            print("\n⚠️ PARTIAL SUCCESS (90-95%) - May need more epochs.")
        else:
            print("\n❌ MULTI-SHAPE OVERFIT FAILED!")
            print("   Check: latent code initialization or learning rate.")

    # Save plot
    plot_path = Path("checkpoints") / f"overfit_multi_shape_{len(shape_ids)}_shapes.png"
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

    return model, latent_codes, losses, accuracies


def test_multi_shape():
    """Test multi-shape overfit."""
    cache_dir = Path("data/cache")

    from shape_gen.db.session import get_session
    from shape_gen.db.shape_repository import ShapeRepository

    with get_session() as session:
        repo = ShapeRepository(session)
        all_ids = repo.get_all_shape_ids()
        shape_ids = all_ids[:5]  # First 5 shapes

    if not shape_ids:
        print("❌ No shapes found!")
        return

    print(f"Using shape IDs: {shape_ids}")

    run_overfit_multi_shape(
        cache_dir=cache_dir,
        shape_ids=shape_ids,
        epochs=300,
        points_per_batch=4096,
        latent_dim=128,
        hidden_dim=512,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )


if __name__ == "__main__":
    test_multi_shape()