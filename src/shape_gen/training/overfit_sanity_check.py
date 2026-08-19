"""Overfit sanity check: ensure network can memorize 1-5 shapes."""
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
    """
    Plot loss and accuracy curves from overfit training.

    Args:
        losses: List of loss values per epoch
        accuracies: List of accuracy values per epoch
        save_path: Path to save the plot (optional)
        title: Plot title
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Loss
    ax1.plot(losses, linewidth=2, color='blue')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Training Loss', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)

    # Add horizontal line for final loss
    if losses:
        ax1.axhline(y=losses[-1], color='red', linestyle='--',
                   alpha=0.5, label=f'Final: {losses[-1]:.4f}')
        ax1.legend()

    # Plot 2: Accuracy
    ax2.plot(accuracies, linewidth=2, color='green')
    ax2.axhline(y=0.95, color='red', linestyle='--',
               linewidth=2, label='95% Threshold')
    ax2.axhline(y=0.90, color='orange', linestyle='--',
               alpha=0.5, label='90% Threshold')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy', fontsize=12)
    ax2.set_title('Training Accuracy', fontsize=14, fontweight='bold')
    ax2.set_ylim(0, 1.05)
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    # Add final accuracy annotation
    if accuracies:
        final_acc = accuracies[-1]
        ax2.annotate(
            f'Final: {final_acc:.2%}',
            xy=(len(accuracies)-1, final_acc),
            xytext=(len(accuracies)*0.6, final_acc + 0.08),
            arrowprops=dict(arrowstyle='->', color='black', lw=1),
            fontsize=12,
            fontweight='bold',
            color='darkgreen' if final_acc > 0.95 else 'darkred',
        )

    # Add overall title
    fig.suptitle(title, fontsize=16, fontweight='bold')
    plt.tight_layout()

    # Save or show
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"📊 Plot saved to: {save_path}")
    else:
        plt.show()

    plt.close()


def run_overfit_sanity_check(
    cache_dir: Path,
    shape_ids: list[int],
    latent_dim: int = 128,
    hidden_dim: int = 256,
    num_frequencies: int = 6,
    points_per_batch: int = 4096,
    epochs: int = 500,
    learning_rate: float = 1e-4,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    latent_reg_weight: float = 1e-4,
    save_plot: bool = True,
) -> tuple:
    """
    Run overfit sanity check on 1-5 shapes.

    The network should achieve >95% accuracy on training set.
    If not, there's a bug in the pipeline.
    """
    print("=" * 70)
    print("🧪 OVERFIT SANITY CHECK")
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
    ).to(device)

    print(f"\nModel parameters: {model.count_parameters():,}")

    # Latent codes (trainable embeddings)
    latent_codes = nn.Embedding(len(shape_ids), latent_dim).to(device)
    nn.init.normal_(latent_codes.weight, mean=0.0, std=0.01)

    # Optimizer
    optimizer = optim.Adam(
        list(model.parameters()) + list(latent_codes.parameters()),
        lr=learning_rate,
    )
    loss_fn = nn.BCEWithLogitsLoss()

    # Training loop
    print("\n🏋️ Training...")
    model.train()

    losses = []
    accuracies = []
    best_acc = 0.0
    best_epoch = 0

    for epoch in tqdm(range(epochs), desc="Epochs"):
        total_loss = 0.0
        total_acc = 0.0
        num_batches = 0

        for shape_ids_batch, points, labels in dataloader:
            points = points.to(device)
            labels = labels.to(device)

            # Get latent codes for this batch
            batch_indices = torch.tensor(range(len(shape_ids_batch)), device=device)
            z = latent_codes(batch_indices)

            # Forward pass
            logits = model(points, z).squeeze(-1)

            # Loss with regularization
            loss = loss_fn(logits, labels) + latent_reg_weight * z.pow(2).mean()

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

        # Track best accuracy
        if avg_acc > best_acc:
            best_acc = avg_acc
            best_epoch = epoch + 1

        # Print progress
        if (epoch + 1) % 50 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:3d}: loss={avg_loss:.4f}, acc={avg_acc:.4f}")

    # Final evaluation
    print("\n" + "=" * 70)
    print("📊 FINAL RESULTS")
    print("=" * 70)

    # Evaluate on training set
    model.eval()
    with torch.no_grad():
        all_preds = []
        all_labels = []
        all_logits = []

        for _, points, labels in dataloader:
            points = points.to(device)
            labels = labels.to(device)
            batch_indices = torch.tensor(range(len(shape_ids)), device=device)
            z = latent_codes(batch_indices)
            logits = model(points, z).squeeze(-1)
            pred = (torch.sigmoid(logits) > 0.5).float()
            all_preds.append(pred.cpu())
            all_labels.append(labels.cpu())
            all_logits.append(logits.cpu())

        all_preds = torch.cat(all_preds)
        all_labels = torch.cat(all_labels)
        all_logits = torch.cat(all_logits)
        final_acc = (all_preds == all_labels).float().mean().item()

        # Per-shape accuracy (if multiple shapes)
        if len(shape_ids) > 1:
            print(f"\nPer-shape accuracy:")
            for i, shape_id in enumerate(shape_ids):
                mask = (torch.tensor(range(len(all_labels))) % len(shape_ids) == i)
                shape_acc = (all_preds[mask] == all_labels[mask]).float().mean().item()
                print(f"  Shape {shape_id}: {shape_acc:.4f} ({shape_acc*100:.2f}%)")

        print(f"\n{'='*70}")
        print(f"  🏆 Best Accuracy: {best_acc:.4f} ({best_acc*100:.2f}%) at epoch {best_epoch}")
        print(f"  📈 Final Accuracy: {final_acc:.4f} ({final_acc*100:.2f}%)")
        print(f"  📉 Final Loss: {losses[-1]:.4f}")
        print(f"{'='*70}")

        # Determine success
        if final_acc > 0.95:
            print("\n✅ OVERFIT SUCCESSFUL! Network can memorize shapes.")
            print("   Pipeline is working correctly. Ready for full training!")
        elif final_acc > 0.90:
            print("\n⚠️ OVERFIT PARTIAL SUCCESS. Accuracy >90% but <95%.")
            print("   Might be acceptable, but consider more epochs or larger model.")
        else:
            print("\n❌ OVERFIT FAILED! Accuracy < 90%.")
            print("   Check: dataset, model architecture, learning rate, or data pipeline.")

    # Save results
    if save_plot:
        plot_path = Path("checkpoints") / "overfit_results.png"
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        plot_overfit_results(
            losses=losses,
            accuracies=accuracies,
            save_path=plot_path,
            title=f"Overfit on {len(shape_ids)} Shapes",
        )

    return model, latent_codes, losses, accuracies


def test_overfit():
    """Test overfit on 5 shapes."""
    cache_dir = Path("data/cache")

    # Get shape IDs from database
    from shape_gen.db.session import get_session
    from shape_gen.db.shape_repository import ShapeRepository

    with get_session() as session:
        repo = ShapeRepository(session)
        all_ids = repo.get_all_shape_ids()
        shape_ids = all_ids[:5]  # Use first 5 shapes

    if not shape_ids:
        print("❌ No shapes found in database!")
        return

    print(f"Using shape IDs: {shape_ids}")

    # Run overfit
    run_overfit_sanity_check(
        cache_dir=cache_dir,
        shape_ids=shape_ids,
        epochs=300,
        points_per_batch=4096,
        latent_dim=128,
        hidden_dim=256,
        device="cuda" if torch.cuda.is_available() else "cpu",
        save_plot=True,
    )


if __name__ == "__main__":
    test_overfit()