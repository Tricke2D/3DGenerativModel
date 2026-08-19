"""Run overfit sanity check."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from shape_gen.training.overfit_sanity_check import test_overfit


if __name__ == "__main__":
    test_overfit()