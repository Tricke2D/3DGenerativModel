"""VAE exact match with checkpoint."""
import torch
import torch.nn as nn


class VAEExactMatch(nn.Module):
    """
    VAE yang exact match dengan checkpoint.

    Encoder:
      - Linear(256 → 512)
      - Linear(512 → 512)
      - Linear(512 → 256)
    Decoder:
      - Linear(64 → 256)
      - Linear(256 → 512)
      - Linear(512 → 512)
      - Linear(512 → 256)
    """

    def __init__(self):
        super().__init__()

        # Encoder: 3 layers
        self.encoder = nn.Sequential(
            nn.Linear(256, 512),  # 0
            nn.ReLU(),
            nn.Linear(512, 512),  # 3
            nn.ReLU(),
            nn.Linear(512, 256),  # 6
            nn.ReLU(),
        )

        self.fc_mu = nn.Linear(256, 64)
        self.fc_logvar = nn.Linear(256, 64)

        # Decoder: 4 layers
        self.decoder = nn.Sequential(
            nn.Linear(64, 256),  # 0
            nn.ReLU(),
            nn.Linear(256, 512),  # 3
            nn.ReLU(),
            nn.Linear(512, 512),  # 6
            nn.ReLU(),
            nn.Linear(512, 256),  # 8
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
        z = torch.randn(n_samples, 64, device=device)
        return self.decode(z)