"""Measure the effect of withholding early interactions during replay."""

import argparse
import json
from pathlib import Path

from .events import read_events, sample
from .experiment import experiment


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, help="CSV of source,target,time,value")
    cli.add_argument("--epochs", type=int, default=3)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--missing", type=float, default=0.5)
    args = cli.parse_args()
    rows = read_events(args.input) if args.input else sample()
    print(
        json.dumps(
            experiment(rows, args.epochs, args.seed, args.missing), indent=2, allow_nan=False
        )
    )
