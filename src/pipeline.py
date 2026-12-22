"""Runs the steps in order and writes everything to the output folder.

Outputs:
    column_profile.csv          dtype, n_unique, nulls, min, max per column
    dropped_columns.json        which columns were dropped and why
    variance_by_load.csv        share of each channel's variance explained by load
    clean.parquet / clean.csv   data with constant columns removed
    channels_vs_load.png        scatter grid
    wear_shift_<channel>.png    wear effect at fixed load
    run_summary.json            config used and headline numbers
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

import plotting
import profiling
from config import Config
from load import FeatureSpec, load_dataset, read_feature_specs

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    raw: pd.DataFrame
    clean: pd.DataFrame
    profile: pd.DataFrame
    dropped: list[profiling.ConstantColumn]
    variance_by_load: pd.Series
    artifacts: dict[str, Path]


class EDAPipeline:
    def __init__(self, config: Config):
        self.config = config
        self.specs: list[FeatureSpec] = []
        self.artifacts: dict[str, Path] = {}

    @property
    def out(self) -> Path:
        return self.config.output_dir

    # --- steps -----------------------------------------------------------

    def load(self) -> pd.DataFrame:
        self.specs = read_feature_specs(self.config.features_path)
        df = load_dataset(self.config.data_path, self.specs)
        profiling.check_shape(df, self.config.expected_rows, self.config.expected_cols)
        return df

    def profile(self, df: pd.DataFrame) -> pd.DataFrame:
        profile = profiling.profile_columns(df)
        logger.info("Column profile:\n%s", profile.to_string())
        self._save_csv(profile, "column_profile.csv")
        return profile

    def drop_constants(self, df: pd.DataFrame) -> tuple[pd.DataFrame, list[profiling.ConstantColumn]]:
        dropped = profiling.find_constant_columns(
            df,
            max_unique=self.config.max_unique_for_constant,
            tol=self.config.constant_tol,
        )
        clean = profiling.drop_columns(df, [c.name for c in dropped])

        path = self.out / "dropped_columns.json"
        path.write_text(json.dumps([asdict(c) for c in dropped], indent=2))
        self.artifacts["dropped_columns"] = path
        self._save_table(clean, "clean")
        logger.info("Dropped %d constant columns, %d remain", len(dropped), clean.shape[1])
        return clean, dropped

    def load_effect(self, df: pd.DataFrame) -> pd.Series:
        eta = profiling.variance_explained_by(df, self.config.load_col)
        self._save_csv(eta.to_frame(), "variance_by_load.csv")
        return eta

    def plot(self, df: pd.DataFrame) -> None:
        cfg = self.config
        spec_map = {s.name: s for s in self.specs}
        channels = [c for c in cfg.plot_cols if c in df.columns]
        skipped = set(cfg.plot_cols) - set(channels)
        if skipped:
            logger.warning("Skipping plot columns not in clean data: %s", sorted(skipped))
        if not channels:
            logger.warning("No channels to plot")
            return

        self.artifacts["channels_vs_load"] = plotting.plot_channels_vs_load(
            df, channels, cfg.load_col, cfg.wear_col,
            self.out / "channels_vs_load.png", specs=spec_map,
        )
        first = channels[0]
        self.artifacts[f"wear_shift_{first}"] = plotting.plot_wear_shift_at_load(
            df, first, cfg.load_col, cfg.wear_col,
            self.out / f"wear_shift_{first}.png", specs=spec_map,
        )

    # --- orchestration ---------------------------------------------------

    def run(self) -> PipelineResult:
        self.out.mkdir(parents=True, exist_ok=True)

        raw = self.load()
        profile = self.profile(raw)
        clean, dropped = self.drop_constants(raw)
        eta = self.load_effect(clean)
        self.plot(clean)
        self._write_summary(raw, clean, dropped, eta)

        return PipelineResult(raw, clean, profile, dropped, eta, dict(self.artifacts))

    # --- helpers ---------------------------------------------------------

    def _save_csv(self, df: pd.DataFrame, name: str) -> None:
        path = self.out / name
        df.to_csv(path)
        self.artifacts[path.stem] = path

    def _save_table(self, df: pd.DataFrame, stem: str) -> None:
        try:
            path = self.out / f"{stem}.parquet"
            df.to_parquet(path, index=False)
        except ImportError:
            logger.info("pyarrow not installed, writing CSV instead of parquet")
            path = self.out / f"{stem}.csv"
            df.to_csv(path, index=False)
        self.artifacts[stem] = path

    def _write_summary(self, raw, clean, dropped, eta) -> None:
        summary = {
            "config": self.config.to_dict(),
            "raw_shape": list(raw.shape),
            "clean_shape": list(clean.shape),
            "dropped_columns": [c.name for c in dropped],
            "variance_explained_by_load": {k: round(float(v), 4) for k, v in eta.dropna().items()},
            "artifacts": {k: str(v) for k, v in self.artifacts.items()},
        }
        path = self.out / "run_summary.json"
        path.write_text(json.dumps(summary, indent=2))
        self.artifacts["run_summary"] = path


if __name__ == "__main__":
    result = EDAPipeline(Config.from_json()).run()
    print(result.profile.to_string())
    print("\nDropped columns:")
    for column in result.dropped:
        print(f"  {column.name}: {column.reason}")
    print(f"\nClean table: {result.clean.shape[0]} rows x {result.clean.shape[1]} columns")
    print(result.clean.head().to_string())
