import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DATA_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models" / "wellness_model"

PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

FINAL_DATASET_PATH = PROCESSED_DATA_DIR / "final_wellness_dataset.csv"

BASE_MODEL_NAME = "distilbert-base-uncased"
MAX_LEN = 128
RANDOM_STATE = 42

# Reddit fetch settings
DAYS_WINDOW = 30
MIN_POSTS_REQUIRED = 2

# WEMWBS scale bounds (14 to 70)
WEMWBS_MIN = 14.0
WEMWBS_MAX = 70.0

WELLNESS_LABELS = {
    1: "Low Wellness",
    2: "Moderate Low",
    3: "Moderate High",
    4: "High Wellness",
}

# Reddit API credentials loaded from .env
REDDIT_CLIENT_ID = os.getenv("REDDIT_CLIENT_ID", "")
REDDIT_CLIENT_SECRET = os.getenv("REDDIT_CLIENT_SECRET", "")
REDDIT_USER_AGENT = os.getenv("REDDIT_USER_AGENT", "mental-wellness-app")