"""VAE exact match with checkpoint - using individual layers."""
import torch
import torch.nn as nn


class VAECheckpoint(nn.Module):
    """
    VAE yang exact match dengan checkpoint.
    Menggunakan individual layers agar indexnya match.
    """

    def __init__(self):
        super().__init__()

        # ===== ENCODER =====
        # Layer 0: Linear(256 -> 512) + ReLU
        self.enc_linear_0 = nn.Linear(256, 512)
        self.enc_relu_0 = nn.ReLU()

        # Layer 3: Linear(512 -> 512) + ReLU
        self.enc_linear_3 = nn.Linear(512, 512)
        self.enc_relu_3 = nn.ReLU()

        # Layer 6: Linear(512 -> 256) + ReLU
        self.enc_linear_6 = nn.Linear(512, 256)
        self.enc_relu_6 = nn.ReLU()

        # ===== FC =====
        self.fc_mu = nn.Linear(256, 64)
        self.fc_logvar = nn.Linear(256, 64)

        # ===== DECODER =====
        # Layer 0: Linear(64 -> 256) + ReLU
        self.dec_linear_0 = nn.Linear(64, 256)
        self.dec_relu_0 = nn.ReLU()

        # Layer 3: Linear(256 -> 512) + ReLU
        self.dec_linear_3 = nn.Linear(256, 512)
        self.dec_relu_3 = nn.ReLU()

        # Layer 6: Linear(512 -> 512) + ReLU
        self.dec_linear_6 = nn.Linear(512, 512)
        self.dec_relu_6 = nn.ReLU()

        # Layer 8: Linear(512 -> 256)
        self.dec_linear_8 = nn.Linear(512, 256)

    def encode(self, x):
        # Encoder forward
        h = self.enc_linear_0(x)
        h = self.enc_relu_0(h)
        h = self.enc_linear_3(h)
        h = self.enc_relu_3(h)
        h = self.enc_linear_6(h)
        h = self.enc_relu_6(h)

        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        # Decoder forward
        h = self.dec_linear_0(z)
        h = self.dec_relu_0(h)
        h = self.dec_linear_3(h)
        h = self.dec_relu_3(h)
        h = self.dec_linear_6(h)
        h = self.dec_relu_6(h)
        h = self.dec_linear_8(h)
        return h

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar

    def sample(self, n_samples, device="cpu"):
        z = torch.randn(n_samples, 64, device=device)
        return self.decode(z)