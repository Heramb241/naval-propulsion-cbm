import numpy as np
import pandas as pd
import pytest

from split import group_split, random_split, wear_state_ids, worn_split


@pytest.fixture
def df():
    """Same grid as the UCI data (51 x 26 wear states, 9 lever positions), which is not committed."""
    grid = pd.MultiIndex.from_product(
        [
            np.linspace(0.95, 1.0, 51).round(3),
            np.linspace(0.975, 1.0, 26).round(3),
            range(1, 10),
        ],
        names=["kMc", "kMt", "lp"],
    )
    return grid.to_frame(index=False)


def states(part):
    return set(zip(part["kMc"], part["kMt"]))


def test_one_id_per_wear_state(df):
    ids = wear_state_ids(df)
    assert ids.nunique() == 51 * 26
    assert (ids.value_counts() == 9).all()


@pytest.mark.parametrize("split", [group_split, worn_split])
def test_no_wear_state_in_both_train_and_test(df, split):
    train, test = split(df)
    assert len(train) and len(test)
    assert len(train) + len(test) == len(df)
    assert states(train).isdisjoint(states(test))


def test_worn_split_holds_out_only_the_most_worn(df):
    train, test = worn_split(df)
    assert test["kMc"].max() < 0.96 <= train["kMc"].min()


def test_random_split_leaks_wear_states(df):
    train, test = random_split(df)
    assert states(train) & states(test)
