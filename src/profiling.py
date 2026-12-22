"""Basic data checks: shape, dtypes, unique counts, ranges, constant columns."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class ShapeMismatchError(ValueError):
    pass


def check_shape(
    df: pd.DataFrame,
    expected_rows: int | None = None,
    expected_cols: int | None = None,
) -> None:
    rows, cols = df.shape
    problems = []
    if expected_rows is not None and rows != expected_rows:
        problems.append(f"rows: expected {expected_rows}, got {rows}")
    if expected_cols is not None and cols != expected_cols:
        problems.append(f"cols: expected {expected_cols}, got {cols}")
    if problems:
        raise ShapeMismatchError("; ".join(problems))
    logger.info("Shape check passed: %s", df.shape)


def profile_columns(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column: dtype, unique count, nulls, min, max, range."""
    numeric = df.select_dtypes(include="number")
    profile = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "n_unique": df.nunique(dropna=True),
            "n_null": df.isna().sum(),
            "min": numeric.min(),
            "max": numeric.max(),
        }
    )
    profile["range"] = profile["max"] - profile["min"]
    profile.index.name = "column"
    return profile


@dataclass(frozen=True)
class ConstantColumn:
    name: str
    value: float
    reason: str


def find_constant_columns(
    df: pd.DataFrame,
    max_unique: int = 1,
    tol: float = 1e-9,
) -> list[ConstantColumn]:
    """Return columns that carry no information.

    A column is flagged if it has at most `max_unique` distinct values, or if
    it is numeric and its whole spread is below `tol` (catches float noise
    like 0.998 vs 0.99800000001).
    """
    found: list[ConstantColumn] = []
    for col in df.columns:
        series = df[col].dropna()
        if series.empty:
            found.append(ConstantColumn(col, np.nan, "all values are missing"))
            continue

        n_unique = series.nunique()
        first = series.iloc[0]

        if n_unique <= max_unique:
            found.append(
                ConstantColumn(
                    col,
                    float(first),
                    f"only {n_unique} unique value ({first}) across "
                    f"{len(series)} rows",
                )
            )
        elif pd.api.types.is_numeric_dtype(series):
            spread = float(series.max() - series.min())
            if spread < tol:
                found.append(
                    ConstantColumn(
                        col,
                        float(series.mean()),
                        f"spread {spread:.2e} is below tolerance {tol:.0e}",
                    )
                )

    for c in found:
        logger.info("Constant column %s: %s", c.name, c.reason)
    return found


def drop_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    if not columns:
        return df.copy()
    return df.drop(columns=columns)


def variance_explained_by(df: pd.DataFrame, group_col: str) -> pd.Series:
    """Share of each column's variance explained by `group_col` (eta squared).

    Lever position takes a handful of discrete values, so grouping by it and
    comparing between-group to total variance tells us how much of a signal
    is just load. Values near 1 mean load drives almost all of it.
    """
    others = [c for c in df.select_dtypes(include="number").columns if c != group_col]
    group_means = df.groupby(group_col)[others].transform("mean")
    total_var = df[others].var(ddof=0)
    between_var = group_means.var(ddof=0)
    eta_sq = (between_var / total_var).where(total_var > 0)
    return eta_sq.sort_values(ascending=False).rename(f"var_explained_by_{group_col}")
