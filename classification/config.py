from pathlib import Path

# Absolute, anchored to this file: works from any working directory
# (project root for the UI, classification/ for the training scripts).
DATA_FILE = Path(__file__).resolve().parent / "data" / "H2.csv"
ARTIFACTS_DIR = r"artifacts"
DROPPED_COLUMNS = [
    "ReservationStatus",
    "ReservationStatusDate",
    "RequiredCarParkingSpaces",
]
TARGET_CLASSIFICATION = "IsCanceled"
RANDOM_STATE = 42

# Shared evaluation protocol
TEST_SIZE = 0.2
N_SPLITS = 5
KNN_LOGREG_THRESHOLD = 0.65
RF_HGB_THRESHOLD = 0.75  