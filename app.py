"""Maintenance dashboard. Start with: streamlit run app.py (after running src/train.py)."""

import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from config import Config
from load import load_clean, read_feature_specs
from split import TARGETS, group_split
from train import best_model, load_searches

COMPONENTS = {"kMc": "Compressor", "kMt": "Turbine"}
# Own assumption, not a maintenance standard: the worst fifth of each simulated wear range.
THRESHOLDS = {"kMc": 0.96, "kMt": 0.98}
BLUE, GREY, RED = "#338ced", "#8a8a8a", "#dc3c3d"


@st.cache_resource
def load():
    """Data, feature descriptions and the test rows with the saved models' predictions."""
    config = Config.from_json()
    df = load_clean(config)
    specs = {s.name: s for s in read_feature_specs(config.features_path)}
    searches = load_searches(config)
    _, test = group_split(df)
    best = {t: best_model(searches, t) for t in TARGETS}
    predicted = {
        f"{t}_predicted": searches[best[t], t].predict(test.drop(columns=TARGETS)) for t in TARGETS
    }
    return config, df, specs, best, test.assign(**predicted)


def colour(name, names, colours):
    return alt.Color(name, scale=alt.Scale(domain=names, range=colours),
                     legend=alt.Legend(title=None, orient="top"))


def wear_chart(case, target, lever):
    """Predicted and true decay at every lever position, with the warning line."""
    names = ["predicted", "true", "warning line"]
    data = case[["lp", target, f"{target}_predicted"]].set_axis(["lp", "true", "predicted"], axis=1)
    data["warning line"] = THRESHOLDS[target]
    data = data.melt("lp", var_name="line", value_name="value")
    base = alt.Chart(data).encode(
        x=alt.X("lp", title="Lever position", scale=alt.Scale(domain=[1, 9.5])),
        y=alt.Y("value", title=f"Decay coefficient {target}",
                scale=alt.Scale(domain=[0.945 if target == "kMc" else 0.972, 1.002])),
        color=colour("line", names, [BLUE, GREY, RED]),
        tooltip=["line", alt.Tooltip("lp", title="lever position"), alt.Tooltip("value", format=".4f")],
    )
    dash = alt.condition("datum.line == 'warning line'", alt.value([6, 4]), alt.value([1, 0]))
    lines = base.transform_filter("datum.line != 'predicted'").mark_line().encode(strokeDash=dash)
    points = base.transform_filter("datum.line == 'predicted'").mark_point(filled=True, opacity=1).encode(
        size=alt.condition(alt.datum.lp == lever, alt.value(200), alt.value(60))
    )
    return (lines + points).properties(height=280)


def sensor_chart(data, channel, spec, lever):
    curve = alt.Chart(data).mark_line(point=True).encode(
        x=alt.X("lp", title="Lever position", scale=alt.Scale(domain=[1, 9.5])),
        y=alt.Y(channel, title=f"{channel} [{spec.unit}]", scale=alt.Scale(zero=False)),
        color=colour("case", ["selected", "as new"], [BLUE, GREY]),
        tooltip=["case", alt.Tooltip("lp", title="lever position"), channel],
    )
    marker = alt.Chart(data[data["lp"] == lever]).mark_rule(color=GREY, strokeDash=[2, 3]).encode(x="lp")
    return (marker + curve).properties(title=spec.description, height=300)


st.set_page_config(page_title="Propulsion plant wear", layout="wide")
st.title("Wear of a frigate propulsion plant")
st.caption("Simulated data (UCI). All cases shown are wear states the models did not see in training.")

try:
    config, df, specs, best, test = load()
except FileNotFoundError as error:
    st.error(f"File not found: {error.filename}. Follow the setup steps in the README first.")
    st.stop()

left, right = st.columns(2)
lever = left.selectbox("Operating point (lever position)", sorted(test["lp"].unique()), index=4)
state = right.selectbox(
    "Test wear state (true values)",
    sorted(set(zip(test["kMc"], test["kMt"]))),
    format_func=lambda s: f"compressor kMc {s[0]:.3f}, turbine kMt {s[1]:.3f}",
)
case = test[(test["kMc"] == state[0]) & (test["kMt"] == state[1])]
row = case[case["lp"] == lever].iloc[0]

st.subheader("Predicted and true decay (1.0 = as new)")
for column, target in zip(st.columns(2), TARGETS):
    with column:
        predicted, limit = row[f"{target}_predicted"], THRESHOLDS[target]
        st.metric(f"{COMPONENTS[target]} {target}, predicted", f"{predicted:.4f}")
        st.write(f"True value: {row[target]:.4f}. Model: {best[target].replace('_', ' ')}.")
        if predicted < limit:
            st.warning(f"Below the warning line of {limit:.2f}: plan an inspection.", icon="⚠️")
        else:
            st.success(f"Above the warning line of {limit:.2f}.", icon="✅")
        st.altair_chart(wear_chart(case, target, lever))
st.info("The warning lines are this project's own assumption, not a maintenance standard: "
        "the worst fifth of each simulated wear range.")

st.subheader("Sensor curves for the selected case")
st.caption("Compared with the plant as new (kMc = kMt = 1). The dotted line marks the selected lever position.")
as_new = df[(df["kMc"] == 1) & (df["kMt"] == 1)]
curves = pd.concat([case.assign(case="selected"), as_new.assign(case="as new")])
channels = [c for c in config.plot_cols if c in df.columns]
columns = st.columns(3)
for i, channel in enumerate(channels):
    columns[i % 3].altair_chart(sensor_chart(curves, channel, specs[channel], lever))
with st.expander("Show the numbers"):
    st.dataframe(curves[["case", "lp", *channels, *TARGETS]], hide_index=True)
