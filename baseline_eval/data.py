"""Locate and read the Building Data Genome 2 (BDG2) files."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True, slots=True)
class BDG2Paths:
    """Resolved paths to the three BDG2 files we read."""

    metadata: Path
    weather: Path
    electricity: Path

    @classmethod
    def from_root(cls, root: Path) -> "BDG2Paths":
        """Use BDG2's own folder layout, or the three files flat in ``root``."""
        nested = cls(
            metadata=root / "metadata" / "metadata.csv",
            weather=root / "weather" / "weather.csv",
            electricity=root / "meters" / "cleaned" / "electricity_cleaned.csv",
        )
        flat = cls(
            metadata=root / "metadata.csv",
            weather=root / "weather.csv",
            electricity=root / "electricity_cleaned.csv",
        )
        if not nested.metadata.exists() and flat.metadata.exists():
            return flat
        return nested

    def assert_exist(self) -> None:
        missing = [str(p) for p in (self.metadata, self.weather, self.electricity) if not p.exists()]
        if missing:
            raise FileNotFoundError(
                "BDG2 files not found at expected paths:\n  - "
                + "\n  - ".join(missing)
                + "\nDownload BDG2 v1.0 from Zenodo and place it under the configured "
                "--bdg2-root directory. See README.md."
            )


def load_metadata(paths: BDG2Paths) -> pd.DataFrame:
    """Load BDG2 metadata.csv with the columns we actually use."""
    df = pd.read_csv(paths.metadata, low_memory=False)
    # Normalize column names — BDG2 spelling has varied slightly across releases.
    rename = {
        "primaryspaceusage": "primary_use",
        "primarySpaceUsage": "primary_use",
        "yearbuilt": "year_built",
        "yearBuilt": "year_built",
        "site_id": "site_id",
        "siteid": "site_id",
        "building_id": "building_id",
        "buildingid": "building_id",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
    needed = {"building_id", "site_id", "primary_use", "sqm"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(
            f"BDG2 metadata.csv missing expected columns: {sorted(missing)}. "
            f"Got: {sorted(df.columns)}"
        )
    return df
