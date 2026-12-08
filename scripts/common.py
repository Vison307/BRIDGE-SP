import os  # Configure headless figure rendering.
from pathlib import Path  # Resolve paths relative to this release.
import matplotlib as mpl  # Configure editable SVG text.

mpl.use("Agg")  # Render without a desktop or notebook kernel.
import matplotlib.pyplot as plt  # Draw the original publication panels.
import numpy as np  # Manipulate plot-ready numeric arrays.
import pandas as pd  # Read figure tables.
import seaborn as sns  # Draw the original statistical plots.

ROOT = (
    Path(__file__).resolve().parents[1]
)  # Make every script independent of the current directory.
DATA = ROOT / "data"  # Resolve bundled and locally supplied figure inputs.
INCLUDE_PRIVATE = (
    os.environ.get("BRIDGE_SP_INCLUDE_PRIVATE") == "1"
)  # Select local spinal-cord inputs.
FIGURES = ROOT / "figures"  # Keep generated figures out of the source data tree.
SAVE_DPI = int(os.environ.get("FIGURE_DPI", "300"))  # Set raster resolution inside SVG outputs.
mpl.rcParams["svg.fonttype"] = "none"  # Retain editable text instead of outlined glyphs.
mpl.rcParams["svg.hashsalt"] = "BRIDGE-SP"  # Stabilize generated SVG object identifiers.
np.random.seed(0)  # Make strip-plot jitter deterministic.


def output_dir(group: str) -> Path:
    """Create and return the output Path for the figure group named by group (str)."""
    path = FIGURES / group  # Group related panels by analysis.
    path.mkdir(parents=True, exist_ok=True)  # Create the output directory on demand.
    return path  # Return the destination to the plotting entry point.


def read_table(path: Path, **kwargs) -> pd.DataFrame:
    """Read Path path as a DataFrame with round-trip floats and forwarded CSV options."""
    return pd.read_csv(
        path, float_precision="round_trip", **kwargs
    )  # Preserve the stored numeric precision.
