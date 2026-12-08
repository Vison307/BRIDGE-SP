import argparse  # Select all figure groups or a named subset.
import os  # Configure reproducible headless subprocesses.
from pathlib import Path  # Resolve this release from any working directory.
import subprocess  # Run each group with an independent plotting state.
import sys  # Use the same Python environment for every group.
import tempfile  # Place plotting caches outside the repository.

ROOT = Path(__file__).resolve().parent  # Locate the bundled scripts and data.
GROUPS = [
    "leaderboard",
    "benchmark",
    "spatial",
    "abundance",
    "overview",
    "spatch",
    "cosmx",
    "spatialglue",
    "tls",
    "tls_spatial",
    "tls_lopo",
]  # List only publication figure entry points.
parser = argparse.ArgumentParser(
    description="Redraw BRIDGE-SP paper panels from bundled figure data."
)  # Define the command-line entry point.
parser.add_argument(
    "groups", nargs="*", help="Optional groups: " + ", ".join(GROUPS)
)  # Run every group when none is specified.
parser.add_argument(
    "--include-private",
    action="store_true",
    help="Also render panels requiring local private data.",
)  # Explicitly select the additional spinal-cord panels.
args = parser.parse_args()  # Read the selected groups.
selected = args.groups or GROUPS  # Default to every figure group.
environment = os.environ.copy()  # Preserve the user's Python environment.
environment.update(
    {
        "MPLBACKEND": "Agg",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "BRIDGE_SP_INCLUDE_PRIVATE": "1" if args.include_private else "0",
    }
)  # Avoid display and oversized thread-pool requirements.
environment.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "bridge-sp-matplotlib")
)  # Keep the font cache out of Git.
for group in selected:  # Execute each selected figure group once.
    print(f"Rendering {group} ...", flush=True)  # Identify progress for long spatial plots.
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / f"{group}.py")],
        cwd=ROOT,
        env=environment,
        check=True,
    )  # Stop on a failed figure group.
print(
    f"Rendered {len(selected)} groups in {ROOT / 'figures'}", flush=True
)  # Report the completed batch.
