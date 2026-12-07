import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from churn_analysis import data_cleaning  # noqa: E402
from churn_ml import config  # noqa: E402


@pytest.fixture(scope="session")
def clean_df() -> pd.DataFrame:
    if not config.CLEAN_CSV.exists():
        data_cleaning.run()
    return pd.read_csv(config.CLEAN_CSV)


@pytest.fixture(scope="session")
def sample_df(clean_df) -> pd.DataFrame:
    """A stratified ~20% sample (~1,400 rows) so model tests stay fast."""
    sample = clean_df.groupby(config.TARGET, group_keys=False).sample(frac=0.2, random_state=0)
    # groupby().sample() returns rows grouped by class; shuffle so that slices like .iloc[:900] contain both classes
    return sample.sample(frac=1.0, random_state=0).reset_index(drop=True)


@pytest.fixture(scope="session")
def metrics_json() -> dict:
    import json
    path = config.ML_DIR / "metrics.json"
    if not path.exists():
        pytest.skip("run `python run_ml.py` first")
    return json.loads(path.read_text(encoding="utf-8"))
