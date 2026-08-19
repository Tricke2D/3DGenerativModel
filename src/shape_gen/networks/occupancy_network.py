"""Occupancy auto-decoder network (DeepSDF-style)."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from shape_gen.networks.positional_encoding import FourierPositionalEncoding


class OccupancyAutoDecoder(nn.Module):
    """
    Auto-decoder for occupancy fields.

    Takes encoded XYZ + latent code, predicts occupancy logits.
    Latent codes are trainable per-shape (optimized alongside network weights).
    """

    def __init__(
            self,
            latent_dim: int = 128,
            hidden_dim: int = 512,
            num_frequencies: int = 6,
            num_layers: int = 8,
            skip_connection_at: int = 4,
    ):
        """
        Args:
            latent_dim: Dimension of latent code per shape
            hidden_dim: Hidden layer dimension
            num_frequencies: Number of frequency bands for positional encoding
            num_layers: Total number of layers
            skip_connection_at: Layer index to add skip connection
        """
        super().__init__()

        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.skip_connection_at = skip_connection_at

        # Positional encoding
        self.positional_encoding = FourierPositionalEncoding(num_frequencies)
        xyz_encoded_dim = self.positional_encoding.get_output_dim()

        # Input dimension = encoded XYZ + latent code
        input_dim = xyz_encoded_dim + latent_dim

        # Build layers
        self.layers = nn.ModuleList()

        # First layer
        self.layers.append(nn.Linear(input_dim, hidden_dim))

        # Middle layers
        for i in range(1, num_layers - 1):
            if i == skip_connection_at:
                # Skip connection: add input to hidden_dim
                self.layers.append(nn.Linear(hidden_dim + input_dim, hidden_dim))
            else:
                self.layers.append(nn.Linear(hidden_dim, hidden_dim))

        # Final layer
        self.layers.append(nn.Linear(hidden_dim, 1))

        # Activation
        self.activation = nn.ReLU()

    def forward(self, xyz: torch.Tensor, latent_code: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            xyz: (B, N, 3) coordinates
            latent_code: (B, latent_dim) latent code per shape

        Returns:
            (B, N, 1) occupancy logits (before sigmoid)
        """
        # Encode coordinates
        xyz_encoded = self.positional_encoding(xyz)  # (B, N, xyz_dim)

        # Expand latent code to match points
        latent_expanded = latent_code.unsqueeze(1).expand(-1, xyz.shape[1], -1)  # (B, N, latent_dim)

        # Concatenate
        inp = torch.cat([xyz_encoded, latent_expanded], dim=-1)  # (B, N, input_dim)

        # Forward through layers with skip connection
        h = inp
        for i, layer in enumerate(self.layers):
            if i == 0:
                h = self.activation(layer(h))
            elif i == self.skip_connection_at:
                # Skip connection: concatenate input
                h = torch.cat([h, inp], dim=-1)
                h = self.activation(layer(h))
            elif i == len(self.layers) - 1:
                # Final layer: no activation
                h = layer(h)
            else:
                h = self.activation(layer(h))

        return h  # (B, N, 1)

    def get_input_dim(self) -> int:
        """Return input dimension (encoded XYZ + latent)."""
        return self.positional_encoding.get_output_dim() + self.latent_dim

    def count_parameters(self) -> int:
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)