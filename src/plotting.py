"""Plots of sensor channels against load, coloured by wear."""

from __future__ import annotations

import logging
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed; we only save files
import matplotlib.pyplot as plt
import pandas as pd

from load import FeatureSpec

logger = logging.getLogger(__name__)


def _label(col: str, specs: dict[str, FeatureSpec] | None) -> str:
    if specs and col in specs:
        s = specs[col]
        return f"{s.description} ({s.unit})" if s.unit else s.description
    return col


def plot_channels_vs_load(
    df: pd.DataFrame,
    channels: list[str],
    load_col: str,
    wear_col: str,
    out_path: str | Path,
    specs: dict[str, FeatureSpec] | None = None,
    ncols: int = 3,
) -> Path:
    """Scatter each channel against load, coloured by a wear coefficient.

    If load drives the signal, points stack into tight bands at each lever
    position, and the colour (wear) only moves them a little within a band.
    """
    missing = [c for c in [load_col, wear_col, *channels] if c not in df.columns]
    if missing:
        raise KeyError(f"Columns not in data: {missing}")

    nrows = math.ceil(len(channels) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.4 * nrows), squeeze=False,
                             layout="constrained")

    scatter = None
    for ax, col in zip(axes.flat, channels):
        scatter = ax.scatter(
            df[load_col], df[col],
            c=df[wear_col], cmap="viridis", s=4, alpha=0.6, linewidths=0,
        )
        ax.set_title(col, fontsize=11)
        ax.set_xlabel(_label(load_col, specs), fontsize=8)
        ax.set_ylabel(_label(col, specs), fontsize=8)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.3)

    for ax in list(axes.flat)[len(channels):]:
        ax.set_visible(False)

    if scatter is not None:
        cbar = fig.colorbar(scatter, ax=axes.ravel().tolist(), shrink=0.8)
        cbar.set_label(_label(wear_col, specs))

    fig.suptitle(f"Sensor channels vs {load_col}, coloured by {wear_col}")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out_path)
    return out_path


def plot_wear_shift_at_load(
    df: pd.DataFrame,
    channel: str,
    load_col: str,
    wear_col: str,
    out_path: str | Path,
    specs: dict[str, FeatureSpec] | None = None,
) -> Path:
    """Zoom in: channel vs wear, one line per lever position.

    Shows how small the wear effect is next to the jump between load levels.
    """
    fig, ax = plt.subplots(figsize=(7, 4.5))
    grouped = df.groupby([load_col, wear_col])[channel].mean().reset_index()
    for load_value, part in grouped.groupby(load_col):
        ax.plot(part[wear_col], part[channel], marker=".", label=f"{load_col}={load_value:g}")

    ax.set_xlabel(_label(wear_col, specs))
    ax.set_ylabel(_label(channel, specs))
    ax.set_title(f"{channel}: effect of {wear_col} at each {load_col}")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out_path)
    return out_path
