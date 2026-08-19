"""Trainer with mixed precision support."""
import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm


class MixedPrecisionTrainer:
    """
    Trainer with mixed precision (FP16) for 2x speedup.
    """

    def __init__(
            self,
            model: nn.Module,
            optimizer: torch.optim.Optimizer,
            device: str = "cuda",
            use_amp: bool = True,
    ):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.device = device
        self.use_amp = use_amp and device == "cuda"

        if self.use_amp:
            self.scaler = GradScaler()
            print("✅ Mixed precision training enabled (FP16)")
        else:
            print("ℹ️ Mixed precision disabled (using FP32)")

    def train_one_epoch(self, dataloader, loss_fn, reg_weight=1e-4):
        self.model.train()
        total_loss = 0.0
        total_acc = 0.0
        num_batches = 0

        for batch in tqdm(dataloader, desc="Training"):
            shape_ids, points, labels, weights = batch
            points = points.to(self.device)
            labels = labels.to(self.device)
            weights = weights.to(self.device)

            # Get latent codes (assuming embedding)
            batch_indices = torch.tensor(range(len(shape_ids)), device=self.device)
            z = self.latent_codes(batch_indices)

            # Mixed precision forward
            if self.use_amp:
                with autocast():
                    logits = self.model(points, z).squeeze(-1)
                    loss = loss_fn(logits, labels)
                    loss = loss + reg_weight * z.pow(2).mean()

                # Mixed precision backward
                self.optimizer.zero_grad()
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                # Standard forward/backward
                logits = self.model(points, z).squeeze(-1)
                loss = loss_fn(logits, labels) + reg_weight * z.pow(2).mean()

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

            # Metrics
            pred = (torch.sigmoid(logits) > 0.5).float()
            acc = (pred == labels).float().mean().item()

            total_loss += loss.item()
            total_acc += acc
            num_batches += 1

        return {
            'loss': total_loss / num_batches,
            'accuracy': total_acc / num_batches,
        }