"""Train ABMIL with patient-level k-fold cross-validation.

    python scripts/train.py --config configs/default.yaml
    python scripts/train.py --config configs/default.yaml --model meanpool --out_dir runs/meanpool
    python scripts/train.py --config configs/synthetic.yaml          # no data needed

Any TrainConfig field can be overridden as --field value.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import fields
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from msimil.train import TrainConfig, run_cv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    known, rest = ap.parse_known_args()
    cfg_dict = yaml.safe_load(Path(known.config).read_text()) or {}

    names = {f.name for f in fields(TrainConfig)}
    it = iter(rest)
    for tok in it:
        key = tok.lstrip("-").replace("-", "_")
        if key not in names:
            sys.exit(f"Unknown option {tok}. Valid: {sorted(names)}")
        cfg_dict[key] = yaml.safe_load(next(it))  # parses ints, floats, lists
    run_cv(TrainConfig(**cfg_dict))


if __name__ == "__main__":
    main()
