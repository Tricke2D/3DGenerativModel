"""Overfit sanity check v2 - Debug version with better configuration."""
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


def plot_overfit_results(
        losses: list,
        accuracies: list,
        save_path: Path = None,
        title: str = "Overfit Sanity Check",
):
    """Plot loss and accuracy curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(losses, linewidth=2, color='blue')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Loss')
    ax1.grid(True, alpha=0.3)
    if losses:
        ax1.axhline(y=losses[-1], color='red', linestyle='--', alpha=0.5)

    ax2.plot(accuracies, linewidth=2, color='green')
    ax2.axhline(y=0.95, color='red', linestyle='--', linewidth=2, label='95%')
    ax2.axhline(y=0.90, color='orange', linestyle='--', alpha=0.5, label='90%')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Training Accuracy')
    ax2.set_ylim(0, 1.05)
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    if accuracies:
        final_acc = accuracies[-1]
        ax2.annotate(
            f'Final: {final_acc:.2%}',
            xy=(len(accuracies) - 1, final_acc),
            xytext=(len(accuracies) * 0.6, final_acc + 0.08),
            arrowprops=dict(arrowstyle='->', color='black', lw=1),
            fontsize=12,
            fontweight='bold',
        )

    fig.suptitle(title, fontsize=16, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"📊 Plot saved to: {save_path}")
    else:
        plt.show()
    plt.close()


def run_overfit_sanity_check_v2(
        cache_dir: Path,
        shape_ids: list[int],
        latent_dim: int = 256,  # INCREASED
        hidden_dim: int = 512,  # INCREASED
        num_frequencies: int = 6,
        points_per_batch: int = 8192,  # INCREASED
        epochs: int = 500,  # INCREASED
        learning_rate: float = 5e-4,  # INCREASED
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        latent_reg_weight: float = 1e-4,
        save_plot: bool = True,
) -> tuple:
    """
    Run overfit sanity check with better configuration.
    """
    print("=" * 70)
    print("🧪 OVERFIT SANITY CHECK V2 (DEBUG)")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Number of shapes: {len(shape_ids)}")
    print(f"Shape IDs: {shape_ids}")
    print(f"Points per batch: {points_per_batch}")
    print(f"Epochs: {epochs}")
    print(f"Latent dimension: {latent_dim}")
    print(f"Hidden dimension: {hidden_dim}")
    print(f"Learning rate: {learning_rate}")
    print("=" * 70)

    # Check cache files exist
    print("\n📁 Checking cache files...")
    for shape_id in shape_ids:
        cache_file = cache_dir / f"shape_{shape_id}_occupancy.npz"
        if cache_file.exists():
            size = cache_file.stat().st_size / 1024 / 1024
            print(f"  ✅ shape_{shape_id}: {size:.2f} MB")
            # Load and check content
            data = np.load(cache_file)
            points = data["points"]
            labels = data["labels"]
            print(f"     Points: {len(points)}, Inside: {(labels == 1).sum()}, Outside: {(labels == 0).sum()}")
        else:
            print(f"  ❌ shape_{shape_id}: NOT FOUND!")
            return None, None, None, None

    # Create dataset - use ALL points, not subsampled
    dataset = ShapeOccupancyDataset(
        cache_dir=cache_dir,
        shape_ids=shape_ids,
        points_per_batch=points_per_batch,
    )
    dataloader = DataLoader(dataset, batch_size=len(shape_ids), shuffle=True)

    # Create model - BIGGER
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

    # Optimizer with higher LR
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
            loss = loss_fn(logits, labels) + latent_reg_weight * z.pow(2).mean()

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

        if (epoch + 1) % 50 == 0:
            print(f"  Epoch {epoch + 1:3d}: loss={avg_loss:.4f}, acc={avg_acc:.4f}")

    # Final evaluation
    print("\n" + "=" * 70)
    print("📊 FINAL RESULTS")
    print("=" * 70)

    model.eval()
    with torch.no_grad():
        all_preds = []
        all_labels = []

        for _, points, labels in dataloader:
            points = points.to(device)
            labels = labels.to(device)
            batch_indices = torch.tensor(range(len(shape_ids)), device=device)
            z = latent_codes(batch_indices)
            logits = model(points, z).squeeze(-1)
            pred = (torch.sigmoid(logits) > 0.5).float()
            all_preds.append(pred.cpu())
            all_labels.append(labels.cpu())

        all_preds = torch.cat(all_preds)
        all_labels = torch.cat(all_labels)
        final_acc = (all_preds == all_labels).float().mean().item()

        print(f"\n  🏆 Best Accuracy: {best_acc:.4f} ({best_acc * 100:.2f}%)")
        print(f"  📈 Final Accuracy: {final_acc:.4f} ({final_acc * 100:.2f}%)")
        print(f"  📉 Final Loss: {losses[-1]:.4f}")

        if final_acc > 0.95:
            print("\n✅ OVERFIT SUCCESSFUL! Ready for full training!")
        elif final_acc > 0.90:
            print("\n⚠️ PARTIAL SUCCESS (90-95%) - May need more epochs.")
        else:
            print("\n❌ OVERFIT FAILED (<90%). Checking pipeline...")
            print("   Possible issues:")
            print("   1. Cache files might be empty/corrupt")
            print("   2. Points might not have correct labels")
            print("   3. Model architecture issue")

    if save_plot:
        plot_path = Path("checkpoints") / "overfit_results_v2.png"
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        plot_overfit_results(
            losses=losses,
            accuracies=accuracies,
            save_path=plot_path,
            title=f"Overfit V2 - {len(shape_ids)} Shapes",
        )

    return model, latent_codes, losses, accuracies


def test_overfit_v2():
    """Run overfit v2 with debug info."""
    cache_dir = Path("data/cache")

    from shape_gen.db.session import get_session
    from shape_gen.db.shape_repository import ShapeRepository

    with get_session() as session:
        repo = ShapeRepository(session)
        all_ids = repo.get_all_shape_ids()
        shape_ids = all_ids[:5]

    if not shape_ids:
        print("❌ No shapes found!")
        return

    print(f"Using shape IDs: {shape_ids}")

    run_overfit_sanity_check_v2(
        cache_dir=cache_dir,
        shape_ids=shape_ids,
        epochs=500,
        points_per_batch=8192,
        latent_dim=256,
        hidden_dim=512,
        device="cuda" if torch.cuda.is_available() else "cpu",
        save_plot=True,
    )


if __name__ == "__main__":
    test_overfit_v2()