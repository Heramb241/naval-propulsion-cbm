import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

SRC = Path(__file__).resolve().parent
CONFIG_PATH = SRC.parent / "config.json"


@dataclass
class Config:
    data_path : Path
    features_path : Path
    output_dir : Path = Path("./output")

    # Expected shape of the raw file. Set to None to skip the check
    # (useful when the same code runs on a different dataset).
    expected_rows: int | None = 11934
    expected_cols: int | None = 18

    # A column counts as constant if it has <= this many unique values,
    # or if its spread (max - min) is below constant_tol.
    max_unique_for_constant: int = 1
    constant_tol: float = 1e-9

    # Columns used by the plotting step.
    load_col: str = "lp"
    wear_col: str = "kMc"
    plot_cols: list[str] = field(
        default_factory=lambda: ["GTT", "T48", "P48", "mf", "GGn", "TIC"]
    )

    @classmethod
    def from_json(cls, path: str | Path = CONFIG_PATH) -> "Config":
        """Relative paths in the file are relative to src/, wherever the script is started."""
        raw = json.loads(Path(path).read_text())
        for key in ("data_path", "features_path", "output_dir"):
            if key in raw:
                raw[key] = (SRC / raw[key]).resolve()
        return cls(**raw)

    def to_dict(self) -> dict:
        d = asdict(self)
        for key in ("data_path", "features_path", "output_dir"):
            d[key] = str(d[key])
        return d
