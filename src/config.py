"""The settings in config.yaml, the project folders, and saving figures."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save figures as .png files, no windows
import matplotlib.pyplot as plt
import yaml

ROOT = Path(__file__).resolve().parents[1]  # the project folder (src/ is inside it)
OUT = ROOT / "outputs"  # tables and figures
ART = ROOT / "artifacts"  # the saved models

settings = yaml.safe_load((ROOT / "config.yaml").read_text())
SEED = settings["seed"]
DATA_FILE = ROOT / settings["data_file"]
TEST_SIZE = settings["test_size"]
CV_FOLDS = settings["cv_folds"]
RARE_SHARE = settings["rare_category_share"]
PCA_VARIANCE = settings["pca_variance"]


def save(name):
    """Save the current figure in outputs/."""
    plt.tight_layout()
    plt.savefig(OUT / name)
    plt.close("all")
