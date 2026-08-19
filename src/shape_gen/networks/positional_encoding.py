"""Fourier positional encoding for 3D coordinates."""
import torch
import torch.nn as nn


class FourierPositionalEncoding(nn.Module):
    """
    Map 3D coordinates to higher-dimensional Fourier features.

    This helps MLPs learn high-frequency functions (standard technique from NeRF).
    Input: (x,y,z) -> Output: [x,y,z, sin(f*x), cos(f*x), sin(f*y), cos(f*y), ...]
    """

    def __init__(self, num_frequencies: int = 6):
        """
        Args:
            num_frequencies: Number of frequency bands (default: 6)
        """
        super().__init__()
        self.num_frequencies = num_frequencies
        self.freq_bands = 2.0 ** torch.arange(num_frequencies)  # [1, 2, 4, 8, 16, 32]

    def forward(self, xyz: torch.Tensor) -> torch.Tensor:
        """
        Encode 3D coordinates.

        Args:
            xyz: (..., 3) tensor of 3D coordinates

        Returns:
            (..., 3 + 3*2*num_frequencies) encoded features
        """
        # Start with original coordinates
        encoded = [xyz]

        # Add sin/cos of each frequency for each coordinate
        for freq in self.freq_bands:
            scaled = xyz * freq
            encoded.append(torch.sin(scaled))
            encoded.append(torch.cos(scaled))

        return torch.cat(encoded, dim=-1)

    def get_output_dim(self) -> int:
        """Return dimension of encoded features."""
        return 3 + 3 * 2 * self.num_frequencies