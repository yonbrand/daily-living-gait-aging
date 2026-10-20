"""Paths and the analysis settings the manuscript uses.

Paths come from config/paths.yaml (see config/paths.example.yaml). Every analysis setting
is a named constant here; nothing reads environment variables.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class MapPaths:
    raw_dir: Path
    features_dir: Path
    visits: Path
    recording_season: Path
    radc_long: Path
    radc_cross: Path
    radc_long_followup: Path


@dataclass(frozen=True)
class NhanesPaths:
    dir: Path
    summary: Path
    labels: Path
    mortality: Path


@dataclass(frozen=True)
class Paths:
    results: Path
    output: Path
    weights: Path
    map: MapPaths
    nhanes: NhanesPaths

    @property
    def figures(self) -> Path:
        return self.output / "figures"

    @property
    def tables(self) -> Path:
        return self.output / "tables"


def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else REPO / path


def load_paths(config_file: Path | None = None) -> Paths:
    config_file = config_file or REPO / "config" / "paths.yaml"
    if not config_file.exists():
        config_file = REPO / "config" / "paths.example.yaml"
    with open(config_file, encoding="utf-8") as f:
        c = yaml.safe_load(f)
    return Paths(
        results=_resolve(c["results_dir"]),
        output=_resolve(c["output_dir"]),
        weights=_resolve(c["weights_dir"]),
        map=MapPaths(**{k: _resolve(v) for k, v in c["map"].items()}),
        nhanes=NhanesPaths(**{k: _resolve(v) for k, v in c["nhanes"].items()}),
    )
