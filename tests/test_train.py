import numpy as np
import pandas as pd
import pytest

from split import TARGETS
from train import MODELS, fit_model


@pytest.fixture
def train():
    """Small wear grid with two sensors that depend on load and wear."""
    grid = pd.MultiIndex.from_product(
        [np.linspace(0.95, 1.0, 6), np.linspace(0.975, 1.0, 5), range(1, 4)],
        names=["kMc", "kMt", "lp"],
    ).to_frame(index=False)
    grid["T48"] = 100 * grid["lp"] - 50 * grid["kMc"]
    grid["mf"] = grid["lp"] - grid["kMt"]
    return grid


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("name", MODELS)
def test_model_trains_without_seeing_the_targets(train, name, target):
    model = fit_model(name, train, target).best_estimator_
    assert list(model.feature_names_in_) == ["lp", "T48", "mf"]
    predicted = model.predict(train[model.feature_names_in_])
    assert ((predicted > 0.9) & (predicted < 1.05)).all()
