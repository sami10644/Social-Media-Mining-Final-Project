"""Shared filesystem paths for the FoS link prediction project."""

from pathlib import Path
import os
import warnings


warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)


ROOT_DIR = Path(__file__).resolve().parents[2]
FOS_DATA_DIR = Path(os.environ.get("FOS_DATA_DIR", ROOT_DIR / "fos" / "Art_Business"))
RESULTS_DIR = Path(os.environ.get("FOS_RESULTS_DIR", ROOT_DIR / "results"))
RESULTS_DATA_DIR = RESULTS_DIR / "data"
PLOTS_DIR = RESULTS_DIR / "plots"


def ensure_results_dirs() -> None:
    """Create output directories used by the pipeline scripts."""
    RESULTS_DATA_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
