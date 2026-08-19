"""Evaluate occupancy network - Correct architecture from checkpoint."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
import numpy as np
from shape_gen.networks.occupancy_network import OccupancyAutoDecoder
from shape_gen.data.balanced_occupancy_dataset import BalancedShapeOccupancyDataset
from shape_gen.db.session import get_session
from shape_gen.db.shape_repository import ShapeRepository


def main():
    print("🚀 EVALUATING OCCUPANCY NETWORK")
    print("=" * 70)

    CACHE_DIR = Path("data/cache")
    CHECKPOINT_DIR = Path("checkpoints")
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # ===== ARCHITECTURE DARI CHECKPOINT =====
    LATENT_DIM = 256
    HIDDEN_DIM = 512
    NUM_FREQUENCIES = 6
    NUM_LAYERS = 6
    SKIP_AT = 3

    print(f"Architecture:")
    print(f"  Latent dim: {LATENT_DIM}")
    print(f"  Hidden dim: {HIDDEN_DIM}")
    print(f"  Num layers: {NUM_LAYERS}")
    print(f"  Skip at: {SKIP_AT}")
    print("=" * 70)

    # Load checkpoint
    checkpoint_path = CHECKPOINT_DIR / "best_model_balanced.pt"
    if not checkpoint_path.exists():
        checkpoint_path = CHECKPOINT_DIR / "best_model.pt"
        if not checkpoint_path.exists():
            print("❌ No checkpoint found!")
            return

    print(f"📁 Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)

    # Create model with correct architecture
    model = OccupancyAutoDecoder(
        latent_dim=LATENT_DIM,
        hidden_dim=HIDDEN_DIM,
        num_frequencies=NUM_FREQUENCIES,
        num_layers=NUM_LAYERS,
        skip_connection_at=SKIP_AT,
    ).to(DEVICE)

    # Load weights
    model.load_state_dict(checkpoint['model_state'])
    print(f"✅ Model loaded ({model.count_parameters():,} params)")

    # Check if latent codes in checkpoint
    if 'latent_state' in checkpoint:
        print("✅ Latent codes found in checkpoint")
    else:
        print("⚠️ No latent codes in checkpoint")
        return

    # Get shape IDs from database
    with get_session() as session:
        repo = ShapeRepository(session)
        all_shape_ids = repo.get_all_shape_ids()

    # Get shapes with cache
    available_caches = []
    for f in CACHE_DIR.glob("shape_*_occupancy.npz"):
        try:
            sid = int(f.stem.split("_")[1])
            available_caches.append(sid)
        except:
            continue

    shape_ids = [sid for sid in all_shape_ids if sid in available_caches]
    print(f"📁 Shapes with cache: {len(shape_ids)}")

    # Use subset for quick evaluation
    eval_ids = shape_ids[:30]

    # Create dataset
    dataset = BalancedShapeOccupancyDataset(
        cache_dir=CACHE_DIR,
        shape_ids=eval_ids,
        points_per_batch=2048,
        balance_ratio=0.5,
    )

    from torch.utils.data import DataLoader
    eval_loader = DataLoader(dataset, batch_size=5, shuffle=False)

    # Load latent codes
    latent_codes = torch.nn.Embedding(len(shape_ids), LATENT_DIM).to(DEVICE)
    latent_codes.load_state_dict(checkpoint['latent_state'])

    # ===== EVALUATION =====
    print("\n📊 Evaluating on 30 shapes...")
    model.eval()
    total_acc = 0.0
    num_batches = 0

    with torch.no_grad():
        for shape_ids_batch, points, labels in eval_loader:
            points = points.to(DEVICE)
            labels = labels.to(DEVICE)

            batch_indices = torch.tensor(
                [shape_ids.index(sid) for sid in shape_ids_batch],
                device=DEVICE
            )
            z = latent_codes(batch_indices)

            logits = model(points, z).squeeze(-1)
            pred = (torch.sigmoid(logits) > 0.5).float()
            acc = (pred == labels).float().mean().item()
            total_acc += acc
            num_batches += 1

    avg_acc = total_acc / num_batches
    print(f"\n📊 Accuracy: {avg_acc:.4f} ({avg_acc*100:.2f}%)")

    print("\n✅ Evaluation complete!")


if __name__ == "__main__":
    main()