"""Gradient norm of every linear layer, by depth and normalization, at initialization.

Random inputs and labels, one backward pass, five seeds, no training.
Writes results/depth_gradients.csv.
"""

import csv
import re
from pathlib import Path

import numpy as np

from neuralforge.experiments import run_depth_study

OUT = Path(__file__).resolve().parent.parent / "results" / "depth_gradients.csv"


def main():
    rows = []
    for seed in range(5):
        np.random.seed(1000 + seed)  # the random data; the weights use `seed`
        for norm, depths in run_depth_study(seed=seed, verbose=False).items():
            for depth, grads in depths.items():
                for name, value in grads.items():
                    match = re.fullmatch(r"linear_(\d+)\.weight", name)
                    if match:
                        rows.append([norm, depth, seed, int(match.group(1)) + 1, f"{value:.6e}"])
    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["normalization", "depth", "seed", "layer", "gradient_norm"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
