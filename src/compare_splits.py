"""Print a markdown table of test errors for each split, using untuned models."""

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import Config
from load import load_dataset, read_feature_specs
from profiling import check_shape, drop_columns, find_constant_columns
from split import TARGETS, group_split, random_split, wear_state_ids, worn_split

if __name__ == "__main__":
    config = Config.from_json("../config.json")
    df = load_dataset(config.data_path, read_feature_specs(config.features_path))
    check_shape(df, config.expected_rows, config.expected_cols)
    constant = find_constant_columns(df, config.max_unique_for_constant, config.constant_tol)
    df = drop_columns(df, [c.name for c in constant])
    features = [c for c in df.columns if c not in TARGETS]
    ids = wear_state_ids(df)

    print("| Split | Shared wear states | Model | kMc MAE | kMc R² | kMt MAE | kMt R² |")
    print("|---|---|---|---|---|---|---|")
    for split_name, split in [
        ("Random", random_split),
        ("Group", group_split),
        ("Most worn", worn_split),
    ]:
        train, test = split(df)
        shared = len(set(ids[train.index]) & set(ids[test.index]))
        for model_name, model in [
            ("Linear regression", make_pipeline(StandardScaler(), LinearRegression())),
            ("Random forest", RandomForestRegressor(random_state=42, n_jobs=-1)),
        ]:
            cells = []
            for target in TARGETS:
                predicted = model.fit(train[features], train[target]).predict(test[features])
                cells.append(f"{mean_absolute_error(test[target], predicted):.5f}")
                cells.append(f"{r2_score(test[target], predicted):.3f}")
            print(f"| {split_name} | {shared} | {model_name} | {' | '.join(cells)} |")
