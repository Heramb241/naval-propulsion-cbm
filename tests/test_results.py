import pandas as pd

from config import SRC
from evaluate import RESULTS, SPLITS, markdown_table
from split import TARGETS
from train import MODELS


def test_metrics_file_is_complete():
    metrics = pd.read_csv(RESULTS / "metrics.csv")
    assert list(metrics.columns) == ["split", "model", "target", "mae", "r2"]
    assert len(metrics) == len(SPLITS) * len(MODELS) * len(TARGETS)
    assert metrics.notna().all().all()


def test_readme_table_matches_the_metrics_file():
    readme = (SRC.parent / "README.md").read_text(encoding="utf-8")
    assert markdown_table(pd.read_csv(RESULTS / "metrics.csv")) in readme
