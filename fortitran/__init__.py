import yaml

from .data import PilotPattern
from .model import FortiTran


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def build_pilots(cfg):
    return PilotPattern(**cfg["grid"], **cfg["pilots"])


def build_model(cfg):
    pilots = build_pilots(cfg)
    return FortiTran(
        num_subcarriers=cfg["grid"]["num_subcarriers"],
        num_symbols=cfg["grid"]["num_symbols"],
        num_pilot_subcarriers=pilots.shape[0],
        num_pilot_symbols=pilots.shape[1],
        **cfg["model"],
    )
