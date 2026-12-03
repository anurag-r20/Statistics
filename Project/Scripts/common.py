"""
Shared paths for the course-project scripts.

Importing this module puts the repository root (which holds the general samplers,
Stochastic_Gradient_MCMC.py, Metropolis_Hastings.py, ...) and this Scripts folder on
sys.path, so the scripts can be run from any working directory.
"""

import json
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPTS_DIR.parent
REPO_ROOT = PROJECT_DIR.parent
RESULTS_DIR = PROJECT_DIR / "Results"
FIG_DIR = PROJECT_DIR / "Figures"
MANIFEST_DIR = RESULTS_DIR / "manifests"

for p in (REPO_ROOT, SCRIPTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def save_json(obj, path: Path) -> Path:
    """Write obj as indented JSON, creating the parent folder."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    return path


def load_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
