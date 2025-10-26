# Import pytest to allow conditional skips
import pytest
# Import pandas and numpy for basic checks
import pandas as pd, numpy as np
# Import helpers to locate data folders
from .conftest import processed_dir, features_dir

# Define a smoke test that checks if processed data exists (optional)
def test_processed_dir_exists():
    # Skip this test if the folder is missing (e.g., CI without dataset)
    if not processed_dir().exists():
        pytest.skip("processed data not present; run prepare.py first")
    # Assert directory exists when expected
    assert processed_dir().exists()

# Define a test to validate yamnet.parquet schema if present
def test_yamnet_parquet_schema_if_present():
    # Compose the path to the parquet file
    parquet_path = features_dir() / "yamnet.parquet"
    # Skip if file not present (pipeline not executed yet)
    if not parquet_path.exists():
        pytest.skip("yamnet.parquet not found; run yamnet_embed.py first")
    # Read the parquet file into a DataFrame
    df = pd.read_parquet(parquet_path)
    # Assert required columns exist (label and path)
    assert "label" in df.columns and "path" in df.columns
    # Assert there are at least some feature columns (>= 16 is a weak check)
    assert len([c for c in df.columns if c not in ("label", "path")]) >= 16
