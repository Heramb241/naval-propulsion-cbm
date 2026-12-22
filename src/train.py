"""Tune and train each model on the group split, one model per target.

Writes the fitted grid searches to outputs/models/<model>_<target>.joblib. The test wear states stay unused here.
"""

from __future__ import annotations

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import Config
from load import load_clean
from split import TARGETS, group_split, wear_state_ids

# name: (model, small parameter grid)
MODELS = {
    "linear": (make_pipeline(StandardScaler(), LinearRegression()), {}),
    "random_forest": (
        RandomForestRegressor(random_state=42),
        {"max_features": [0.5, 1.0], "min_samples_leaf": [1, 3]},
    ),
    "gradient_boosting": (
        GradientBoostingRegressor(n_estimators=300, random_state=42),
        {"learning_rate": [0.05, 0.1], "max_depth": [3, 5]},
    ),
}


def fit_model(name: str, train: pd.DataFrame, target: str) -> GridSearchCV:
    """Grid search in which no wear state is in both a fitting and a validation fold."""
    model, grid = MODELS[name]
    search = GridSearchCV(
        model, grid, scoring="neg_mean_absolute_error", cv=GroupKFold(3), n_jobs=-1
    )
    return search.fit(
        train.drop(columns=TARGETS), train[target], groups=wear_state_ids(train)
    )



def load_searches(config: Config) -> dict[tuple[str, str], GridSearchCV]:
    """Saved models, keyed by (model name, target)."""
    folder = config.output_dir / "models"
    return {(n, t): joblib.load(folder / f"{n}_{t}.joblib") for n in MODELS for t in TARGETS}


def best_model(searches: dict[tuple[str, str], GridSearchCV], target: str) -> str:
    """Name of the best model by cross-validation, not by its test score."""
    return max(MODELS, key=lambda name: searches[name, target].best_score_)


if __name__ == "__main__":
    config = Config.from_json()
    train, _ = group_split(load_clean(config))
    out = config.output_dir / "models"
    out.mkdir(parents=True, exist_ok=True)

    for name in MODELS:
        for target in TARGETS:
            search = fit_model(name, train, target)
            joblib.dump(search, out / f"{name}_{target}.joblib")
            print(f"{name} {target}: CV MAE {-search.best_score_:.5f} {search.best_params_}", flush=True)
