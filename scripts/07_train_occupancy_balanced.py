"""Balanced training for CPU - Fast & effective."""
import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from shape_gen.networks.occupancy_network import OccupancyAutoDecoder
from shape_gen.data.balanced_occupancy_dataset import BalancedShapeOccupancyDataset
from shape_gen.db.session import get_session
from shape_gen.db.shape_repository import ShapeRepository


def main():
    print("🚀 BALANCED OCCUPANCY TRAINING (CPU OPTIMIZED)")
    print("=" * 80)

    # =============================================
    # KONFIGURASI BALANCED UNTUK CPU
    # =============================================
    CACHE_DIR = Path("data/cache")
    CHECKPOINT_DIR = Path("checkpoints")
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    LATENT_DIM = 256  # Turun dari 512
    HIDDEN_DIM = 512  # Turun dari 1024
    NUM_FREQUENCIES = 6  # Turun dari 8
    POINTS_PER_BATCH = 4096  # Turun dari 8192
    BATCH_SIZE = 4
    EPOCHS = 100  # Turun dari 500
    LEARNING_RATE = 1e-4
    LATENT_REG = 1e-4

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Device: {DEVICE}")
    print(f"Latent dim: {LATENT_DIM}")
    print(f"Hidden dim: {HIDDEN_DIM}")
    print(f"Points per batch: {POINTS_PER_BATCH}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Epochs: {EPOCHS}")
    print("=" * 80)

    # Load shape IDs
    with get_session() as session:
        repo = ShapeRepository(session)
        all_shape_ids = repo.get_all_shape_ids()

    # Cek cache
    available_caches = []
    for f in CACHE_DIR.glob("shape_*_occupancy.npz"):
        try:
            sid = int(f.stem.split("_")[1])
            available_caches.append(sid)
        except:
            continue

    shape_ids = [sid for sid in all_shape_ids if sid in available_caches]
    print(f"\n📁 Shapes with cache: {len(shape_ids)}")

    if len(shape_ids) < 50:
        print("❌ Not enough shapes!")
        return

    # Split train/val (80/20)
    np.random.seed(42)
    np.random.shuffle(shape_ids)
    split_idx = int(len(shape_ids) * 0.8)
    train_ids = shape_ids[:split_idx]
    val_ids = shape_ids[split_idx:]

    print(f"📚 Train shapes: {len(train_ids)}")
    print(f"📖 Val shapes: {len(val_ids)}")

    # Dataset
    train_dataset = BalancedShapeOccupancyDataset(
        cache_dir=CACHE_DIR,
        shape_ids=train_ids,
        points_per_batch=POINTS_PER_BATCH,
        balance_ratio=0.5,
    )
    val_dataset = BalancedShapeOccupancyDataset(
        cache_dir=CACHE_DIR,
        shape_ids=val_ids,
        points_per_batch=POINTS_PER_BATCH,
        balance_ratio=0.5,
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # Model - LEBIH KECIL
    model = OccupancyAutoDecoder(
        latent_dim=LATENT_DIM,
        hidden_dim=HIDDEN_DIM,
        num_frequencies=NUM_FREQUENCIES,
        num_layers=6,  # Turun dari 8
        skip_connection_at=3,
    ).to(DEVICE)

    print(f"\nModel parameters: {model.count_parameters():,}")

    # Latent codes mapping
    all_ids = train_ids + val_ids
    shape_to_idx = {sid: i for i, sid in enumerate(all_ids)}
    latent_codes = nn.Embedding(len(all_ids), LATENT_DIM).to(DEVICE)
    nn.init.normal_(latent_codes.weight, mean=0.0, std=0.01)

    # Optimizer
    optimizer = optim.Adam(
        list(model.parameters()) + list(latent_codes.parameters()),
        lr=LEARNING_RATE,
        weight_decay=1e-5,
    )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',
        factor=0.5,
        patience=15,
    )

    loss_fn = nn.BCEWithLogitsLoss()

    # Training
    print("\n🏋️ Starting training...")

    train_losses = []
    train_accs = []
    val_losses = []
    val_accs = []
    best_val_acc = 0.0
    best_epoch = 0
    patience_counter = 0
    max_patience = 20

    for epoch in tqdm(range(EPOCHS), desc="Epochs"):
        # Train
        model.train()
        total_train_loss = 0.0
        total_train_acc = 0.0
        num_train_batches = 0

        for shape_ids_batch, points, labels in train_loader:
            points = points.to(DEVICE)
            labels = labels.to(DEVICE)

            batch_indices = torch.tensor(
                [shape_to_idx[sid.item()] for sid in shape_ids_batch],
                device=DEVICE
            )
            z = latent_codes(batch_indices)

            logits = model(points, z).squeeze(-1)
            loss = loss_fn(logits, labels) + LATENT_REG * z.pow(2).mean()

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            pred = (torch.sigmoid(logits) > 0.5).float()
            acc = (pred == labels).float().mean().item()

            total_train_loss += loss.item()
            total_train_acc += acc
            num_train_batches += 1

        avg_train_loss = total_train_loss / num_train_batches
        avg_train_acc = total_train_acc / num_train_batches

        # Validation
        model.eval()
        total_val_loss = 0.0
        total_val_acc = 0.0
        num_val_batches = 0

        with torch.no_grad():
            for shape_ids_batch, points, labels in val_loader:
                points = points.to(DEVICE)
                labels = labels.to(DEVICE)

                batch_indices = torch.tensor(
                    [shape_to_idx[sid.item()] for sid in shape_ids_batch],
                    device=DEVICE
                )
                z = latent_codes(batch_indices)

                logits = model(points, z).squeeze(-1)
                loss = loss_fn(logits, labels) + LATENT_REG * z.pow(2).mean()

                pred = (torch.sigmoid(logits) > 0.5).float()
                acc = (pred == labels).float().mean().item()

                total_val_loss += loss.item()
                total_val_acc += acc
                num_val_batches += 1

        avg_val_loss = total_val_loss / num_val_batches
        avg_val_acc = total_val_acc / num_val_batches

        train_losses.append(avg_train_loss)
        train_accs.append(avg_train_acc)
        val_losses.append(avg_val_loss)
        val_accs.append(avg_val_acc)

        # Save best
        if avg_val_acc > best_val_acc:
            best_val_acc = avg_val_acc
            best_epoch = epoch
            patience_counter = 0

            torch.save({
                'epoch': epoch,
                'model_state': model.state_dict(),
                'latent_state': latent_codes.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'train_acc': avg_train_acc,
                'val_acc': avg_val_acc,
                'shape_to_idx': shape_to_idx,
            }, CHECKPOINT_DIR / 'best_model_balanced.pt')

            print(f"\n  💾 Saved (val_acc={avg_val_acc:.4f})")
        else:
            patience_counter += 1

        # Early stopping
        if patience_counter >= max_patience:
            print(f"\n  ⏹️ Early stopping at epoch {epoch + 1}")
            break

        # Scheduler
        scheduler.step(avg_val_acc)

        # Progress
        if (epoch + 1) % 10 == 0 or epoch == 0:
            current_lr = optimizer.param_groups[0]['lr']
            print(
                f"\n  Epoch {epoch + 1}: train_acc={avg_train_acc:.4f}, val_acc={avg_val_acc:.4f}, lr={current_lr:.6f}")

    # Final results
    print("\n" + "=" * 80)
    print("📊 FINAL RESULTS")
    print("=" * 80)
    print(f"  Best val acc: {best_val_acc:.4f} ({best_val_acc * 100:.2f}%) at epoch {best_epoch + 1}")
    print(f"  Final train acc: {train_accs[-1]:.4f} ({train_accs[-1] * 100:.2f}%)")
    print(f"  Final val acc: {val_accs[-1]:.4f} ({val_accs[-1] * 100:.2f}%)")
    print("=" * 80)
    print("✅ Training complete!")


if __name__ == "__main__":
    main()