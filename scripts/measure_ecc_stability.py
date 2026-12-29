"""Measure how far rounding-level input noise moves the Python registration of the parity bursts."""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.generate_tauri_parity_fixtures import (
    BURST_NAMES,
    FIXTURES,
    FRAME_NAMES,
    STABILITY_LIMIT_PX,
    STABILITY_NOISE,
    STABILITY_TRIALS,
    burst_stability,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=STABILITY_TRIALS)
    parser.add_argument("--noise", type=float, default=STABILITY_NOISE)
    args = parser.parse_args()
    for label, names in (("known unstable example", FRAME_NAMES), ("pipeline fixture", BURST_NAMES)):
        shifts = burst_stability([FIXTURES / name for name in names], args.trials, args.noise)
        for index, row in enumerate(shifts, 1):
            verdict = "stable" if row.max() <= STABILITY_LIMIT_PX else "unstable"
            print(f"{label}, frame {index}: median {np.median(row):.5f} px, "
                  f"max {row.max():.5f} px, {verdict}")


if __name__ == "__main__":
    main()
