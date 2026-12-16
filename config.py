DATA_FILE = r"data\H2.csv"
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
RF_HGB_THRESHOLD = 0.7  