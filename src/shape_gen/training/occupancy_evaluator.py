"""Evaluasi occupancy network per-shape using IoU."""
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm


@torch.no_grad()
def compute_iou_per_shape(model, latent_codes, dataset, device="cpu") -> dict[int, float]:
    """
    Compute IoU (Intersection over Union) per shape.

    IoU = |pred_inside ∩ gt_inside| / |pred_inside ∪ gt_inside|
    More robust than accuracy for imbalanced classes.
    """
    model.eval()
    iou_per_shape = {}
    all_iou = []

    print("📊 Computing IoU per shape...")

    for idx in tqdm(range(len(dataset)), desc="Shapes"):
        try:
            shape_id, points, labels = dataset[idx]
            points = points.unsqueeze(0).to(device)
            labels = labels.to(device)

            # Get latent code for this shape
            z = latent_codes(torch.tensor([idx], device=device))

            # Predict occupancy
            logits = model(points, z).squeeze(-1)
            pred = (torch.sigmoid(logits) > 0.5).float()

            # Compute IoU
            intersection = ((pred == 1) & (labels == 1)).sum().item()
            union = ((pred == 1) | (labels == 1)).sum().item()
            iou = intersection / union if union > 0 else 0.0

            iou_per_shape[shape_id] = iou
            all_iou.append(iou)

        except Exception as e:
            print(f"  ⚠️ Error on shape {idx}: {e}")
            iou_per_shape[shape_id] = 0.0
            all_iou.append(0.0)

    # Statistics
    mean_iou = np.mean(all_iou)
    median_iou = np.median(all_iou)
    std_iou = np.std(all_iou)

    print(f"\n📊 IoU Statistics:")
    print(f"  Mean: {mean_iou:.4f}")
    print(f"  Median: {median_iou:.4f}")
    print(f"  Std: {std_iou:.4f}")
    print(f"  Min: {np.min(all_iou):.4f}")
    print(f"  Max: {np.max(all_iou):.4f}")

    # Histogram
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(all_iou, bins=20, edgecolor='black')
    ax.axvline(x=0.7, color='r', linestyle='--', label='Threshold 0.7')
    ax.axvline(x=mean_iou, color='g', linestyle='-', label=f'Mean {mean_iou:.3f}')
    ax.set_xlabel('IoU')
    ax.set_ylabel('Number of Shapes')
    ax.set_title('IoU Distribution per Shape')
    ax.legend()

    plot_path = Path("checkpoints") / "iou_distribution.png"
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(plot_path)
    print(f"📊 Plot saved to: {plot_path}")

    return iou_per_shape


def flag_low_quality_shapes(iou_per_shape: dict[int, float], threshold: float = 0.7) -> list[int]:
    """Return list of shape IDs with IoU below threshold."""
    low_quality = [sid for sid, iou in iou_per_shape.items() if iou < threshold]
    print(f"\n🚨 Shapes with IoU < {threshold}: {len(low_quality)}")
    if low_quality:
        print(f"  IDs: {low_quality[:10]}{'...' if len(low_quality) > 10 else ''}")
    return low_quality