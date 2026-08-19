"""Neural network architectures."""

from shape_gen.networks.positional_encoding import FourierPositionalEncoding
from shape_gen.networks.occupancy_network import OccupancyAutoDecoder

__all__ = [
    "FourierPositionalEncoding",
    "OccupancyAutoDecoder",
]