from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Model directory
MODEL_DIR = PROJECT_ROOT / "models"

# Documentation directory
DOCS_DIR = PROJECT_ROOT / "docs"

# Project information
PROJECT_NAME = "SLEEPWISE AI"
PROJECT_VERSION = "0.1.0"

# Machine learning configuration
RANDOM_STATE = 42
TEST_SIZE = 0.20

# Create directories if they do not exist
for directory in [
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    MODEL_DIR,
    DOCS_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)