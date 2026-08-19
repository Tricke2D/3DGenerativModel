"""VAE for latent shape codes."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ShapeLatentVAE(nn.Module):
    """
    VAE that operates on latent shape codes (128-dim) from occupancy network.

    Encodes shape_latent (128-dim) -> VAE latent (32-dim)
    Decodes VAE latent (32-dim) -> reconstructed shape_latent (128-dim)
    """

    def __init__(
            self,
            shape_latent_dim: int = 256,  # Harus sesuai dengan checkpoint
            vae_latent_dim: int = 32,
            hidden_dim: int = 256,
    ):
        super().__init__()

        self.shape_latent_dim = shape_latent_dim
        self.vae_latent_dim = vae_latent_dim

        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(shape_latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        self.fc_mu = nn.Linear(hidden_dim, vae_latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, vae_latent_dim)

        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(vae_latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, shape_latent_dim),
        )

    def encode(self, shape_latent: torch.Tensor) -> tuple:
        """Encode shape latent to VAE latent parameters."""
        h = self.encoder(shape_latent)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Reparameterization trick."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode VAE latent to shape latent."""
        return self.decoder(z)

    def forward(self, shape_latent: torch.Tensor) -> tuple:
        """Full forward pass."""
        mu, logvar = self.encode(shape_latent)
        z = self.reparameterize(mu, logvar)
        reconstructed = self.decode(z)
        return reconstructed, mu, logvar

    def sample(self, n_samples: int, device: str = "cpu") -> torch.Tensor:
        """Sample new shape latents from prior."""
        z = torch.randn(n_samples, self.vae_latent_dim, device=device)
        return self.decode(z)