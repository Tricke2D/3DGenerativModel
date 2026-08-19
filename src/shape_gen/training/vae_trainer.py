"""VAE training utilities."""
import torch
import torch.nn.functional as F
from torch import optim


class VAETrainer:
    def __init__(
            self,
            model,
            device: str,
            learning_rate: float = 1e-3,
            beta: float = 0.5,
            weight_decay: float = 1e-5,
    ):
        self.model = model.to(device)
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        self.device = device
        self.beta = beta

    def compute_loss(self, x: torch.Tensor, reconstructed: torch.Tensor,
                     mu: torch.Tensor, logvar: torch.Tensor) -> tuple:
        """
        VAE loss: reconstruction (MSE) + KL divergence.
        """
        # Reconstruction loss
        recon_loss = F.mse_loss(reconstructed, x, reduction='mean')

        # KL divergence
        kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

        # Total loss with beta weighting
        total_loss = recon_loss + self.beta * kl_loss

        return total_loss, recon_loss, kl_loss

    def train_one_epoch(self, dataloader) -> dict:
        self.model.train()
        total_loss = 0.0
        total_recon = 0.0
        total_kl = 0.0
        n_batches = 0

        for batch in dataloader:
            x = batch[0].to(self.device)

            reconstructed, mu, logvar = self.model(x)
            loss, recon_loss, kl_loss = self.compute_loss(x, reconstructed, mu, logvar)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            total_recon += recon_loss.item()
            total_kl += kl_loss.item()
            n_batches += 1

        return {
            'loss': total_loss / n_batches,
            'recon_loss': total_recon / n_batches,
            'kl_loss': total_kl / n_batches,
        }

    @torch.no_grad()
    def validate(self, dataloader) -> dict:
        self.model.eval()
        total_loss = 0.0
        total_recon = 0.0
        total_kl = 0.0
        n_batches = 0

        for batch in dataloader:
            x = batch[0].to(self.device)
            reconstructed, mu, logvar = self.model(x)
            loss, recon_loss, kl_loss = self.compute_loss(x, reconstructed, mu, logvar)

            total_loss += loss.item()
            total_recon += recon_loss.item()
            total_kl += kl_loss.item()
            n_batches += 1

        return {
            'loss': total_loss / n_batches,
            'recon_loss': total_recon / n_batches,
            'kl_loss': total_kl / n_batches,
        }