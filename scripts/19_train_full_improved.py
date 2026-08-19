"""Full training script with all improvements."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
from datetime import datetime

from shape_gen.networks.occupancy_network import OccupancyAutoDecoder
from shape_gen.data.balanced_occupancy_dataset_v2 import BalancedOccupancyDatasetV2
from shape_gen.training.mixed_precision_trainer import MixedPrecisionTrainer
from shape_gen.training.optimizer_factory import create_optimizer, create_scheduler
from shape_gen.training.ema import EMA
from shape_gen.db.session import get_session
from shape_gen.db.shape_repository import ShapeRepository


def main():
    print("🚀 IMPROVED TRAINING (ALL OPTIMIZATIONS)")
    print("=" * 80)

    # ===== CONFIGURATION =====
    CACHE_DIR = Path("data/cache")
    CHECKPOINT_DIR = Path("checkpoints/improved")
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    # Model config
    LATENT_DIM = 256
    HIDDEN_DIM = 512
    NUM_FREQUENCIES = 6
    NUM_LAYERS = 6
    SKIP_AT = 3

    # Training config
    POINTS_PER_BATCH = 8192
    BATCH_SIZE = 4
    EPOCHS = 300
    LEARNING_RATE = 1e-3
    WEIGHT_DECAY = 1e-4
    BALANCE_RATIO = 0.5

    # Advanced config
    USE_AMP = True  # Mixed precision
    USE_EMA = True  # Exponential moving average
    EMA_DECAY = 0.999
    GRAD_ACCUMULATION_STEPS = 2

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Device: {DEVICE}")
    print(f"Epochs: {EPOCHS}")
    print(f"Learning Rate: {LEARNING_RATE}")
    print(f"Weight Decay: {WEIGHT_DECAY}")
    print(f"Balance Ratio: {BALANCE_RATIO}")
    print(f"Mixed Precision: {USE_AMP}")
    print(f"EMA: {USE_EMA}")
    print(f"Grad Accumulation: {GRAD_ACCUMULATION_STEPS}")
    print("=" * 80)

    # ===== LOAD DATA =====
    print("\n📊 Loading shapes...")

    with get_session() as session:
        repo = ShapeRepository(session)
        all_shape_ids = repo.get_all_shape_ids()

    available_caches = []
    for f in CACHE_DIR.glob("shape_*_occupancy.npz"):
        try:
            sid = int(f.stem.split("_")[1])
            available_caches.append(sid)
        except:
            continue

    shape_ids = [sid for sid in all_shape_ids if sid in available_caches]
    print(f"✅ Loaded {len(shape_ids)} shapes")

    # Split
    np.random.seed(42)
    np.random.shuffle(shape_ids)
    split_idx = int(len(shape_ids) * 0.8)
    train_ids = shape_ids[:split_idx]
    val_ids = shape_ids[split_idx:]

    print(f"📚 Train: {len(train_ids)}")
    print(f"📖 Val: {len(val_ids)}")

    # ===== CREATE DATASETS =====
    train_dataset = BalancedOccupancyDatasetV2(
        cache_dir=CACHE_DIR,
        shape_ids=train_ids,
        points_per_batch=POINTS_PER_BATCH,
        balance_ratio=BALANCE_RATIO,
        use_class_weights=True,
    )

    val_dataset = BalancedOccupancyDatasetV2(
        cache_dir=CACHE_DIR,
        shape_ids=val_ids,
        points_per_batch=POINTS_PER_BATCH,
        balance_ratio=BALANCE_RATIO,
        use_class_weights=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=True if DEVICE == "cuda" else False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True if DEVICE == "cuda" else False,
    )

    # ===== CREATE MODEL =====
    model = OccupancyAutoDecoder(
        latent_dim=LATENT_DIM,
        hidden_dim=HIDDEN_DIM,
        num_frequencies=NUM_FREQUENCIES,
        num_layers=NUM_LAYERS,
        skip_connection_at=SKIP_AT,
    )

    print(f"\nModel parameters: {model.count_parameters():,}")

    # ===== LATENT CODES =====
    all_ids = train_ids + val_ids
    shape_to_idx = {sid: i for i, sid in enumerate(all_ids)}
    latent_codes = nn.Embedding(len(all_ids), LATENT_DIM)
    nn.init.normal_(latent_codes.weight, mean=0.0, std=0.01)

    # ===== OPTIMIZER =====
    optimizer = create_optimizer(
        model=model,
        optimizer_type="adamw",
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    # ===== SCHEDULER =====
    scheduler = create_scheduler(
        optimizer=optimizer,
        scheduler_type="onecycle",
        num_epochs=EPOCHS,
        steps_per_epoch=len(train_loader) // GRAD_ACCUMULATION_STEPS,
        max_lr=LEARNING_RATE,
        min_lr=1e-6,
    )

    # ===== EMA =====
    ema = EMA(model, decay=EMA_DECAY, device=DEVICE) if USE_EMA else None

    # ===== TRAINER =====
    loss_fn = nn.BCEWithLogitsLoss(reduction='mean')

    # ===== TRAINING LOOP =====
    print("\n🏋️ Starting training...")

    best_val_acc = 0.0
    patience_counter = 0
    max_patience = 30

    model = model.to(DEVICE)
    latent_codes = latent_codes.to(DEVICE)

    for epoch in range(EPOCHS):
        # ===== TRAIN =====
        model.train()
        total_train_loss = 0.0
        total_train_acc = 0.0
        num_train_batches = 0

        optimizer.zero_grad()

        for batch_idx, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch + 1}")):
            shape_ids_batch, points, labels, weights = batch
            points = points.to(DEVICE)
            labels = labels.to(DEVICE)
            weights = weights.to(DEVICE)

            # Get latent codes
            batch_indices = torch.tensor(
                [shape_to_idx[sid.item()] for sid in shape_ids_batch],
                device=DEVICE
            )
            z = latent_codes(batch_indices)

            # Forward with mixed precision
            if USE_AMP and DEVICE == "cuda":
                with torch.cuda.amp.autocast():
                    logits = model(points, z).squeeze(-1)
                    loss = (loss_fn(logits, labels) * weights).mean()
                    loss = loss + 1e-4 * z.pow(2).mean()

                # Backward with gradient accumulation
                loss = loss / GRAD_ACCUMULATION_STEPS
                torch.cuda.amp.GradScaler().scale(loss).backward()

                if (batch_idx + 1) % GRAD_ACCUMULATION_STEPS == 0:
                    torch.cuda.amp.GradScaler().step(optimizer)
                    torch.cuda.amp.GradScaler().update()
                    optimizer.zero_grad()
                    if scheduler:
                        scheduler.step()
            else:
                # Standard forward
                logits = model(points, z).squeeze(-1)
                loss = (loss_fn(logits, labels) * weights).mean()
                loss = loss + 1e-4 * z.pow(2).mean()

                # Backward with gradient accumulation
                loss = loss / GRAD_ACCUMULATION_STEPS
                loss.backward()

                if (batch_idx + 1) % GRAD_ACCUMULATION_STEPS == 0:
                    optimizer.step()
                    optimizer.zero_grad()
                    if scheduler:
                        scheduler.step()

            # Update EMA
            if ema:
                ema.update()

            # Metrics
            pred = (torch.sigmoid(logits) > 0.5).float()
            acc = (pred == labels).float().mean().item()

            total_train_loss += loss.item() * GRAD_ACCUMULATION_STEPS
            total_train_acc += acc
            num_train_batches += 1

        avg_train_loss = total_train_loss / num_train_batches
        avg_train_acc = total_train_acc / num_train_batches

        # ===== VALIDATION =====
        # Use EMA model for validation
        if ema:
            ema.apply()

        model.eval()
        total_val_loss = 0.0
        total_val_acc = 0.0
        num_val_batches = 0

        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validation"):
                shape_ids_batch, points, labels, _ = batch
                points = points.to(DEVICE)
                labels = labels.to(DEVICE)

                batch_indices = torch.tensor(
                    [shape_to_idx[sid.item()] for sid in shape_ids_batch],
                    device=DEVICE
                )
                z = latent_codes(batch_indices)

                logits = model(points, z).squeeze(-1)
                loss = loss_fn(logits, labels).mean()

                pred = (torch.sigmoid(logits) > 0.5).float()
                acc = (pred == labels).float().mean().item()

                total_val_loss += loss.item()
                total_val_acc += acc
                num_val_batches += 1

        avg_val_loss = total_val_loss / num_val_batches
        avg_val_acc = total_val_acc / num_val_batches

        # Restore model if EMA was used
        if ema:
            ema.restore()

        # ===== SAVE BEST =====
        if avg_val_acc > best_val_acc:
            best_val_acc = avg_val_acc
            patience_counter = 0

            # Save best model
            torch.save({
                'epoch': epoch,
                'model_state': model.state_dict(),
                'latent_state': latent_codes.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'ema_state': ema.state_dict() if ema else None,
                'train_acc': avg_train_acc,
                'val_acc': avg_val_acc,
                'shape_to_idx': shape_to_idx,
            }, CHECKPOINT_DIR / 'best_model_improved.pt')

            print(f"\n  💾 Saved best model (val_acc={avg_val_acc:.4f})")
        else:
            patience_counter += 1

        # ===== EARLY STOPPING =====
        if patience_counter >= max_patience:
            print(f"\n  ⏹️ Early stopping at epoch {epoch + 1}")
            break

        # ===== LOGGING =====
        if (epoch + 1) % 10 == 0:
            current_lr = optimizer.param_groups[0]['lr']
            print(
                f"\n  Epoch {epoch + 1}: train_loss={avg_train_loss:.4f}, train_acc={avg_train_acc:.4f}, val_acc={avg_val_acc:.4f}, lr={current_lr:.6f}")

    # ===== FINAL RESULTS =====
    print("\n" + "=" * 80)
    print("📊 FINAL TRAINING RESULTS")
    print("=" * 80)
    print(f"  Best validation accuracy: {best_val_acc:.4f} ({best_val_acc * 100:.2f}%)")
    print("=" * 80)
    print("✅ Training complete!")


if __name__ == "__main__":
    main()