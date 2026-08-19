"""Incremental overfit: 2 shapes first, then scale up."""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

from shape_gen.networks.occupancy_network import OccupancyAutoDecoder
from shape_gen.data.balanced_occupancy_dataset import BalancedShapeOccupancyDataset


def run_overfit_incremental(
        cache_dir: Path,
        shape_ids: list[int],
        latent_dim: int = 512,  # LARGER
        hidden_dim: int = 512,
        num_frequencies: int = 6,
        points_per_batch: int = 8192,  # MORE POINTS
        epochs: int = 800,
        learning_rate: float = 1e-3,
        balance_ratio: float = 0.5,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    """Incremental overfit from 1 to N shapes."""
    print("=" * 70)
    print(f"🧪 INCREMENTAL OVERFIT: {len(shape_ids)} SHAPES")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Shape IDs: {shape_ids}")
    print(f"Latent dim: {latent_dim}")
    print(f"Hidden dim: {hidden_dim}")
    print(f"Points per batch: {points_per_batch}")
    print(f"Epochs: {epochs}")
    print("=" * 70)

    # Create balanced dataset
    dataset = BalancedShapeOccupancyDataset(
        cache_dir=cache_dir,
        shape_ids=shape_ids,
        points_per_batch=points_per_batch,
        balance_ratio=balance_ratio,
    )
    dataloader = DataLoader(dataset, batch_size=len(shape_ids), shuffle=True)

    # Create model with LARGER latent dim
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
    print("\n🏋️ Training...")
    model.train()

    losses = []
    accuracies = []
    best_acc = 0.0

    for epoch in tqdm(range(epochs), desc="Epochs"):
        total_loss = 0.0
        total_acc = 0.0
        num_batches = 0

        for shape_ids_batch, points, labels in dataloader:
            points = points.to(device)
            labels = labels.to(device)

            batch_indices = torch.tensor(range(len(shape_ids_batch)), device=device)
            z = latent_codes(batch_indices)

            logits = model(points, z).squeeze(-1)
            loss = loss_fn(logits, labels) + 1e-4 * z.pow(2).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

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

        if (epoch + 1) % 100 == 0:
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

        print(f"\nPer-shape accuracy:")
        for i, shape_id in enumerate(shape_ids):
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
            print(f"\n✅ OVERFIT SUCCESSFUL with {len(shape_ids)} shapes!")
            return True
        else:
            print(f"\n❌ OVERFIT FAILED with {len(shape_ids)} shapes.")
            return False


def test_incremental():
    """Test incremental overfit."""
    cache_dir = Path("data/cache")

    from shape_gen.db.session import get_session
    from shape_gen.db.shape_repository import ShapeRepository

    with get_session() as session:
        repo = ShapeRepository(session)
        all_ids = repo.get_all_shape_ids()

    if not all_ids:
        print("❌ No shapes found!")
        return

    # Test different numbers of shapes
    shape_counts = [2, 3, 5]

    for n_shapes in shape_counts:
        print("\n" + "=" * 70)
        print(f"📊 TESTING WITH {n_shapes} SHAPES")
        print("=" * 70)

        shape_ids = all_ids[:n_shapes]

        success = run_overfit_incremental(
            cache_dir=cache_dir,
            shape_ids=shape_ids,
            epochs=500 if n_shapes <= 3 else 800,
            points_per_batch=8192,
            latent_dim=512,
            hidden_dim=512,
            device="cuda" if torch.cuda.is_available() else "cpu",
        )

        if not success and n_shapes == 2:
            print("\n⚠️ Even 2 shapes failed. Something is fundamentally wrong.")
            break


if __name__ == "__main__":
    test_incremental()