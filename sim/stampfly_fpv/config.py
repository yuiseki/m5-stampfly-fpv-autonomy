"""Configuration: YAML files with `base:` inheritance and dotted overrides (key.sub=value)."""
import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIGS = ROOT / "configs"


def _merge(a, b):
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def load_yaml(path):
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = CONFIGS / path
    d = yaml.safe_load(path.read_text())
    base = d.pop("base", None)
    return _merge(load_yaml(path.parent / base), d) if base else d


def load(path="default.yaml", overrides=()):
    """The full configuration: the run config with its vehicle file resolved under cfg['vehicle']."""
    cfg = load_yaml(path)
    pairs = [o.split("=", 1) for o in overrides]
    for key, val in pairs:            # setup=<name>: a physical setup (configs/setups/<name>.yaml) merged first
        if key == "setup":
            cfg = _merge(cfg, load_yaml(CONFIGS / "setups" / f"{val}.yaml"))
    pairs = [(k, v) for k, v in pairs if k != "setup"]
    for key, val in pairs:            # a vehicle file swap first, then the vehicle is resolved, then the rest
        if key == "vehicle":
            cfg["vehicle"] = val
    if isinstance(cfg.get("vehicle"), str):
        cfg["vehicle"] = load_yaml(cfg["vehicle"])
    for key, val in pairs:
        if key == "vehicle":
            continue
        node = cfg
        *head, last = key.split(".")
        for h in head:
            node = node.setdefault(h, {})
        node[last] = yaml.safe_load(val)
    return cfg
