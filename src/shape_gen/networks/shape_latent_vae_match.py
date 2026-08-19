"""VAE for latent shape codes - EXACT MATCH WITH CHECKPOINT."""
import torch
import torch.nn as nn


class ShapeLatentVAEMatch(nn.Module):
    """
    VAE yang exact match dengan checkpoint yang sudah dilatih.

    Architecture from checkpoint:
    - Encoder: 3 linear layers (256→512, 512→512, 512→256)
    - Decoder: 4 linear layers (64→256, 256→512, 512→512, 512→256)
    - Hidden dim: 512
    - VAE latent dim: 64
    """

    def __init__(
            self,
            shape_latent_dim: int = 256,
            vae_latent_dim: int = 64,
            hidden_dim: int = 512,
    ):
        super().__init__()

        self.shape_latent_dim = shape_latent_dim
        self.vae_latent_dim = vae_latent_dim

        # Encoder: 3 layers (256 → 512 → 512 → 256)
        self.encoder = nn.Sequential(
            nn.Linear(shape_latent_dim, hidden_dim),  # 0: 256→512
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),  # 3: 512→512
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),  # 6: 512→256
            nn.ReLU(),
        )

        self.fc_mu = nn.Linear(hidden_dim // 2, vae_latent_dim)  # 256→64
        self.fc_logvar = nn.Linear(hidden_dim // 2, vae_latent_dim)  # 256→64

        # Decoder: 4 layers (64 → 256 → 512 → 512 → 256)
        self.decoder = nn.Sequential(
            nn.Linear(vae_latent_dim, hidden_dim // 2),  # 0: 64→256
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim),  # 3: 256→512
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),  # 6: 512→512
            nn.ReLU(),
            nn.Linear(hidden_dim, shape_latent_dim),  # 8: 512→256
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar

    def sample(self, n_samples, device="cpu"):
        z = torch.randn(n_samples, self.vae_latent_dim, device=device)
        return self.decode(z)