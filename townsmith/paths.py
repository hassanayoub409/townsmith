import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
# TOWNSMITH_MODELS lets the app read models from elsewhere, e.g. a smoke-test run
MODELS_DIR = Path(os.environ.get("TOWNSMITH_MODELS", ROOT / "models"))
PLACES_FILE = DATA_DIR / "places.csv.gz"
RESULTS_FILE = MODELS_DIR / "results.json"


def weights_file(cell: str, models_dir: Path = MODELS_DIR) -> Path:
    return models_dir / f"{cell}.npz"
