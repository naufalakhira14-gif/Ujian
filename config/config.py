from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# PATH
DATA_RAW_PATH = BASE_DIR / "data" / "raw" / "clean_data.csv"
MODEL_DIR = BASE_DIR / "models"

# MLFLOW
MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
MLFLOW_EXPERIMENT_NAME = "Placement Prediction"

# SPLIT
TEST_SIZE = 0.2
RANDOM_STATE = 42

# TARGET
TARGET_CLS = "placement_status"
TARGET_REG = "salary_lpa"

DROP_COLS = "Student_ID"

# THRESHOLD
ACCURACY_THRESHOLD = 0.75