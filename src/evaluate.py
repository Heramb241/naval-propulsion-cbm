"""Score the trained models and write results/metrics.csv and results/plots/.

The group split uses the saved models. The random and most worn splits refit the same
tuned settings on their own training rows. Run train.py first.
"""

from __future__ import annotations

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, r2_score

from config import SRC, Config
from load import load_clean
from split import TARGETS, group_split, random_split, worn_split
from train import MODELS

RESULTS = SRC.parent / "results"
SPLITS = {"group": group_split, "random": random_split, "most_worn": worn_split}


def predict(split: str, search, df: pd.DataFrame, target: str) -> pd.DataFrame:
    train, test = SPLITS[split](df)
    model = search
    if split != "group":
        model = clone(search.best_estimator_).fit(train.drop(columns=TARGETS), train[target])
    predicted = model.predict(test.drop(columns=TARGETS))
    return pd.DataFrame({"true": test[target], "predicted": predicted})


def markdown_table(metrics: pd.DataFrame) -> str:
    """The results table as it appears in the README."""
    lines = [
        "| Split | Model | kMc MAE | kMc R² | kMt MAE | kMt R² |",
        "|---|---|---|---|---|---|",
    ]
    for (split, model), part in metrics.groupby(["split", "model"], sort=False):
        part = part.set_index("target")
        cells = [
            cell
            for t in TARGETS
            for cell in (f"{part.loc[t, 'mae']:.5f}", f"{part.loc[t, 'r2']:.3f}")
        ]
        lines.append(f"| {split} | {model} | {' | '.join(cells)} |")
    return "\n".join(lines)


def plot_predicted_vs_true(predictions: dict[str, tuple[str, pd.DataFrame]], out_path) -> None:
    fig, axes = plt.subplots(1, len(predictions), figsize=(10, 4.8), layout="constrained")
    for ax, (target, (model, p)) in zip(axes, predictions.items()):
        limits = [p.min().min(), p.max().max()]
        ax.plot(limits, limits, color="#666666", linewidth=1, label="perfect prediction")
        ax.scatter(p["true"], p["predicted"], s=10, alpha=0.4, linewidths=0, color="#257de0",
                   label="test row")
        ax.set_title(f"{target} ({model})")
        ax.set_xlabel("true decay coefficient")
        ax.set_ylabel("predicted decay coefficient")
        ax.grid(color="#e7e7e7")
        ax.set_axisbelow(True)
        ax.legend(frameon=False)
    fig.suptitle("Best model per target on wear states not seen in training")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    config = Config.from_json()
    df = load_clean(config)
    searches = {
        (name, target): joblib.load(config.output_dir / "models" / f"{name}_{target}.joblib")
        for name in MODELS
        for target in TARGETS
    }

    jobs = [(split, name, target) for split in SPLITS for name in MODELS for target in TARGETS]
    predictions = dict(zip(jobs, joblib.Parallel(n_jobs=-1)(
        joblib.delayed(predict)(split, searches[name, target], df, target)
        for split, name, target in jobs
    )))

    metrics = pd.DataFrame(
        [
            {
                "split": split,
                "model": name,
                "target": target,
                "mae": mean_absolute_error(p["true"], p["predicted"]),
                "r2": r2_score(p["true"], p["predicted"]),
            }
            for (split, name, target), p in predictions.items()
        ]
    ).round(6)
    RESULTS.mkdir(exist_ok=True)
    metrics.to_csv(RESULTS / "metrics.csv", index=False)
    print(metrics.to_string(index=False))

    # The best model is chosen by cross-validation, not by its test score.
    best = {t: max(MODELS, key=lambda name: searches[name, t].best_score_) for t in TARGETS}
    plot_predicted_vs_true(
        {t: (best[t], predictions["group", best[t], t]) for t in TARGETS},
        RESULTS / "plots" / "predicted_vs_true.png",
    )
