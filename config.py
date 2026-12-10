from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

DEFAULT_DATA_DIR = (
    PROJECT_ROOT
    / "human+activity+recognition+using+smartphones"
    / "UCI HAR Dataset"
    / "UCI HAR Dataset"
)

RESULTS_DIR = PROJECT_ROOT / "results"

ACTIVITY_NAMES = {
    1: "Walking",
    2: "Walking upstairs",
    3: "Walking downstairs",
    4: "Sitting",
    5: "Standing",
    6: "Lying down",
}

ACC_SIGNALS = ("body_acc_x", "body_acc_y", "body_acc_z")
GYRO_SIGNALS = ("body_gyro_x", "body_gyro_y", "body_gyro_z")