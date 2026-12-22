"""Reading the raw files.

Features.txt has one feature per line, e.g.
    1 - Lever position (lp) [ ]
    8 - HP Turbine exit temperature (T48) [C]
    17 - GT Compressor decay state coefficient.

We use the short name in parentheses as the column name. Lines without one
fall back to a known alias or a slug of the long name.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from config import Config
from profiling import check_shape, drop_columns, find_constant_columns

logger = logging.getLogger(__name__)

_LINE_RE = re.compile(r"^\s*(\d+)\s*-\s*(.+?)\s*$")
_ABBR_RE = re.compile(r"\(([^)]+)\)")
_UNIT_RE = re.compile(r"\[([^\]]*)\]")

# The two targets in the UCI file have no abbreviation. These are the names
# used in the original paper.
_KNOWN_ALIASES = {
    "gt compressor decay state coefficient": "kMc",
    "gt turbine decay state coefficient": "kMt",
}


@dataclass(frozen=True)
class FeatureSpec:
    index: int
    name: str        # short column name, e.g. "T48"
    description: str # long name, e.g. "HP Turbine exit temperature"
    unit: str        # e.g. "C", "" if none


def _slugify(text: str) -> str:
    return re.sub(r"[^0-9a-zA-Z]+", "_", text).strip("_").lower()


def parse_feature_line(line: str) -> FeatureSpec | None:
    match = _LINE_RE.match(line)
    if not match:
        return None

    index = int(match.group(1))
    rest = match.group(2)

    unit_match = _UNIT_RE.search(rest)
    unit = unit_match.group(1).strip() if unit_match else ""

    abbr_match = _ABBR_RE.search(rest)
    description = _UNIT_RE.sub("", _ABBR_RE.sub("", rest)).strip().rstrip(".").strip()

    if abbr_match:
        name = abbr_match.group(1).strip()
    else:
        name = _KNOWN_ALIASES.get(description.lower(), _slugify(description))

    return FeatureSpec(index=index, name=name, description=description, unit=unit)


def read_feature_specs(path: str | Path) -> list[FeatureSpec]:
    path = Path(path)
    specs = [
        spec
        for line in path.read_text(encoding="utf-8").splitlines()
        if (spec := parse_feature_line(line)) is not None
    ]
    if not specs:
        raise ValueError(f"No feature lines found in {path}")

    specs.sort(key=lambda s: s.index)
    names = [s.name for s in specs]
    dupes = {n for n in names if names.count(n) > 1}
    if dupes:
        raise ValueError(f"Duplicate column names in {path}: {sorted(dupes)}")

    logger.info("Read %d feature names from %s", len(specs), path)
    return specs


def load_dataset(data_path: str | Path, specs: list[FeatureSpec]) -> pd.DataFrame:
    """Load the whitespace-separated data file and attach column names."""
    data_path = Path(data_path)
    df = pd.read_csv(data_path, sep=r"\s+", header=None, engine="python")

    if df.shape[1] != len(specs):
        raise ValueError(
            f"{data_path} has {df.shape[1]} columns but the features file "
            f"lists {len(specs)}"
        )

    df.columns = [s.name for s in specs]
    logger.info("Loaded %s with shape %s", data_path, df.shape)
    return df


def load_clean(config: Config) -> pd.DataFrame:
    """Load the data, check its shape and drop constant columns."""
    df = load_dataset(config.data_path, read_feature_specs(config.features_path))
    check_shape(df, config.expected_rows, config.expected_cols)
    constant = find_constant_columns(df, config.max_unique_for_constant, config.constant_tol)
    return drop_columns(df, [c.name for c in constant])
