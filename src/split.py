"""Train/test splits. A wear state is one (kMc, kMt) pair, seen at 9 lever positions."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

TARGETS = ["kMc", "kMt"]


def wear_state_ids(df: pd.DataFrame) -> pd.Series:
    return df.groupby(TARGETS).ngroup()


def group_split(
    df: pd.DataFrame, test_size: float = 0.2, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Main split: all rows of a wear state go to the same side."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train, test = next(splitter.split(df, groups=wear_state_ids(df)))
    return df.iloc[train], df.iloc[test]


def worn_split(
    df: pd.DataFrame, kmc_below: float = 0.96
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extrapolation test: hold out the states with the most compressor wear."""
    worn = df["kMc"] < kmc_below
    return df[~worn], df[worn]


def random_split(
    df: pd.DataFrame, test_size: float = 0.2, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Leaks wear states into the test set. Only for comparison in the README."""
    return train_test_split(df, test_size=test_size, random_state=seed)
