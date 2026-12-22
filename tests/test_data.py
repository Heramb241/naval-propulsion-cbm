import pytest

from config import SRC, Config
from load import load_clean, load_dataset, parse_feature_line, read_feature_specs
from split import TARGETS, group_split, wear_state_ids, worn_split
from train import MODELS, load_searches

config = Config.from_json(SRC.parent / "config.example.json")
needs_data = pytest.mark.skipif(not config.data_path.exists(), reason="needs the dataset")
needs_models = pytest.mark.skipif(
    not (config.output_dir / "models").exists(), reason="needs trained models, run src/train.py"
)


@pytest.mark.parametrize(
    "line, name, unit",
    [
        ("8 - HP Turbine exit temperature (T48) [C]", "T48", "C"),
        ("1 - Lever position (lp) [ ]", "lp", ""),
        ("17 - GT Compressor decay state coefficient.", "kMc", ""),
    ],
)
def test_feature_line_is_parsed(line, name, unit):
    spec = parse_feature_line(line)
    assert (spec.name, spec.unit) == (name, unit)


@needs_data
def test_data_has_the_right_shape_and_no_missing_values():
    df = load_dataset(config.data_path, read_feature_specs(config.features_path))
    assert df.shape == (11934, 18)
    assert df.notna().all().all()
    assert set(df.columns) - set(load_clean(config).columns) == {"T1", "P1"}


@needs_data
@pytest.mark.parametrize("split", [group_split, worn_split])
def test_no_wear_state_in_both_train_and_test_on_the_real_data(split):
    df = load_clean(config)
    ids = wear_state_ids(df)
    train, test = split(df)
    assert set(ids[train.index]).isdisjoint(ids[test.index])


@needs_data
@needs_models
def test_saved_models_predict_in_a_sane_range():
    _, test = group_split(load_clean(config))
    searches = load_searches(config)
    for name in MODELS:
        for target in TARGETS:
            predicted = searches[name, target].predict(test.drop(columns=TARGETS))
            assert predicted.min() > 0.9 and predicted.max() < 1.05, (name, target)
