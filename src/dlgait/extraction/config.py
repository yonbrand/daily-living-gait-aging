"""Extraction config: YAML with attribute access."""

import yaml
from pathlib import Path


class Config(dict):
    """Dict with attribute access: cfg.key instead of cfg['key']."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for key, val in self.items():
            if isinstance(val, dict):
                self[key] = Config(val)

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(f"Config has no key '{key}'")

    def __setattr__(self, key, val):
        self[key] = val

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default


def load_config(path: str = None, weights_dir: str = None) -> Config:
    """Load the extraction config; model weight file names are resolved against
    `weights_dir` (the folder holding the ElderNet release assets)."""
    if path is None:
        path = Path(__file__).parent / "config.yaml"
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with open(path, "r") as f:
        raw = yaml.safe_load(f)
    cfg = Config(raw)
    if weights_dir is not None:
        for m in cfg.models.values():
            if m.get("trained_model_path"):
                m["trained_model_path"] = str(Path(weights_dir) / m["trained_model_path"])
    return cfg
