"""Full training script for occupancy network - FINAL FIX."""
import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from shape_gen.networks.occupancy_network import OccupancyAutoDecoder
from shape_gen.data.balanced_occupancy_dataset import BalancedShapeOccupancyDataset
from shape_gen.db.session import get_session
from shape_gen.db.shape_repository import ShapeRepository


def main():
    print("🚀 STARTING FULL OCCUPANCY NETWORK TRAINING")
    print("=" * 70)

    # Konfigurasi
    CACHE_DIR = Path("data/cache")
    CHECKPOINT_DIR = Path("checkpoints")
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    LATENT_DIM = 128
    HIDDEN_DIM = 256
    NUM_FREQUENCIES = 6
    POINTS_PER_BATCH = 2048
    BATCH_SIZE = 4
    EPOCHS = 50
    LEARNING_RATE = 1e-4
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Device: {DEVICE}")
    print(f"Latent dim: {LATENT_DIM}")
    print(f"Hidden dim: {HIDDEN_DIM}")
    print(f"Points per batch: {POINTS_PER_BATCH}")
    print(f"Epochs: {EPOCHS}")
    print("=" * 70)

    # Load shape IDs
    with get_session() as session:
        repo = ShapeRepository(session)
        all_shape_ids = repo.get_all_shape_ids()

    print(f"\n📊 Total shapes available: {len(all_shape_ids)}")

    # Gunakan subset yang sudah punya cache
    available_caches = []
    for f in CACHE_DIR.glob("shape_*_occupancy.npz"):
        try:
            sid = int(f.stem.split("_")[1])
            available_caches.append(sid)
        except:
            continue

    shape_ids = [sid for sid in all_shape_ids if sid in available_caches]
    print(f"📁 Shapes with cache: {len(shape_ids)}")

    if len(shape_ids) < 10:
        print("❌ Not enough shapes with cache! Need at least 10.")
        return

    # Split train/val
    train_ids = shape_ids[:int(len(shape_ids) * 0.8)]
    val_ids = shape_ids[int(len(shape_ids) * 0.8):]

    # === UNTUK TESTING: PAKAI SUBSET KECIL ===
    train_ids = train_ids[:100]
    val_ids = val_ids[:20]

    print(f"📚 Train shapes: {len(train_ids)}")
    print(f"📖 Val shapes: {len(val_ids)}")

    # === FIX: Mapping yang benar ===
    all_ids = train_ids + val_ids
    shape_to_idx = {sid: i for i, sid in enumerate(all_ids)}

    # Create datasets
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

    # Create model
    model = OccupancyAutoDecoder(
        latent_dim=LATENT_DIM,
        hidden_dim=HIDDEN_DIM,
        num_frequencies=NUM_FREQUENCIES,
        num_layers=8,
    ).to(DEVICE)

    print(f"\nModel parameters: {model.count_parameters():,}")

    # === FIX: Latent codes untuk semua shape yang dipakai ===
    latent_codes = nn.Embedding(len(all_ids), LATENT_DIM).to(DEVICE)
    nn.init.normal_(latent_codes.weight, mean=0.0, std=0.01)

    # Optimizer
    optimizer = optim.Adam(
        list(model.parameters()) + list(latent_codes.parameters()),
        lr=LEARNING_RATE,
    )
    loss_fn = nn.BCEWithLogitsLoss()

    # Training
    print("\n🏋️ Starting training...")
    model.train()

    train_losses = []
    train_accs = []
    val_losses = []
    val_accs = []
    best_val_acc = 0.0

    for epoch in tqdm(range(EPOCHS), desc="Epochs"):
        # Train
        model.train()
        total_train_loss = 0.0
        total_train_acc = 0.0
        num_train_batches = 0

        for shape_ids_batch, points, labels in train_loader:
            points = points.to(DEVICE)
            labels = labels.to(DEVICE)

            # === FIX: Gunakan shape_to_idx ===
            batch_indices = torch.tensor(
                [shape_to_idx[sid.item()] for sid in shape_ids_batch],
                device=DEVICE
            )
            z = latent_codes(batch_indices)

            logits = model(points, z).squeeze(-1)
            loss = loss_fn(logits, labels) + 1e-4 * z.pow(2).mean()

            optimizer.zero_grad()
            loss.backward()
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
                loss = loss_fn(logits, labels) + 1e-4 * z.pow(2).mean()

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

        if avg_val_acc > best_val_acc:
            best_val_acc = avg_val_acc
            torch.save({
                'epoch': epoch,
                'model_state': model.state_dict(),
                'latent_state': latent_codes.state_dict(),
                'optimizer_state': optimizer.state_dict(),
            }, CHECKPOINT_DIR / 'best_model.pt')
            print(f"\n  💾 Saved best model (val_acc={avg_val_acc:.4f})")

        if (epoch + 1) % 10 == 0:
            print(f"\n  Epoch {epoch+1}: train_acc={avg_train_acc:.4f}, val_acc={avg_val_acc:.4f}")

    # Final results
    print("\n" + "=" * 70)
    print("📊 FINAL TRAINING RESULTS")
    print("=" * 70)
    print(f"  Best validation accuracy: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)")
    print(f"  Final train accuracy: {train_accs[-1]:.4f} ({train_accs[-1]*100:.2f}%)")
    print(f"  Final validation accuracy: {val_accs[-1]:.4f} ({val_accs[-1]*100:.2f}%)")
    print("=" * 70)
    print("✅ Training complete!")


if __name__ == "__main__":
    main()