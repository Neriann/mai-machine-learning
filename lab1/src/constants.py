from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
TEST_PATH = DATA_DIR / "test.csv"
TRAIN_PATH = DATA_DIR / "train.csv"

TARGET_NAME = "RiskScore"
