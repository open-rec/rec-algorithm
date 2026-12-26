import os
from pathlib import Path

current_path = Path(__file__).resolve()

MODEL_HOME_ENV = "OPENREC_MODEL_HOME"

RANK_DIR = "rank"

# the namespace trained artifacts are filed under, keeping them clear of the pre-trained Douban
# checkpoint that sits at the root of model/rank
DEFAULT_SCENE = "default"


def root_path():
    return current_path.parents[2]


def model_path():
    """
    Legacy per-checkout model directory (`rec-algorithm/model`). Kept for callers that want a local
    scratch location; trained artifacts now go to `model_home()` instead.
    """
    path = root_path() / "model"
    path.mkdir(parents=True, exist_ok=True)
    return path


def model_home():
    """Resolve an explicit store, a distribution checkout or local scratch space."""
    override = os.environ.get(MODEL_HOME_ENV) or os.environ.get("OPENREC_MODEL_ROOT")
    if override:
        return Path(override)
    shared = root_path().parent / "openrec" / "model"
    if (shared / "feature/catalog/feature.catalog.json").is_file():
        return shared
    return root_path() / "model"


def rank_model_path(scene=DEFAULT_SCENE):
    """`model/rank/{scene}`, created on demand."""
    path = model_home() / RANK_DIR / scene
    path.mkdir(parents=True, exist_ok=True)
    return path


def feature_path(scene=DEFAULT_SCENE):
    """The self-contained `model/rank/{scene}` release directory."""
    return rank_model_path(scene)


def feature_file_candidates(model_file):
    """
    Where the feature space belonging to `model_file` might live, best guess first.

    Checkpoints and fitted feature spaces are stored in the same self-contained rank directory.
    """
    model_file = Path(model_file)
    sidecar = model_file.with_suffix(".features.json")
    return [sidecar]


def resolve_feature_file(model_file):
    """The first existing candidate from `feature_file_candidates`, or None."""
    for candidate in feature_file_candidates(model_file):
        if candidate.exists():
            return candidate
    return None
