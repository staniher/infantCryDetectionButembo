# Import pathlib to manage paths relative to the repository root
from pathlib import Path

# Define a helper to locate the project root (where README.md lives)
def project_root() -> Path:
    # Return path two levels up from this file (tests → project root)
    return Path(__file__).resolve().parents[1]

# Define a helper to get data/processed folder
def processed_dir() -> Path:
    # Compose the path to data/processed
    return project_root() / "data" / "processed"

# Define a helper to get data/features folder
def features_dir() -> Path:
    # Compose the path to data/features
    return project_root() / "data" / "features"
