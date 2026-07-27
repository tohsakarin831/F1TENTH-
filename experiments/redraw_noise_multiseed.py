import csv
from pathlib import Path

from noise_robustness_multiseed import plot_aggregated


output_dir = Path("results/noise_robustness_multiseed")
with (output_dir / "noise_multiseed_aggregate.csv").open(
    "r",
    encoding="utf-8",
) as file:
    rows = list(csv.DictReader(file))

plot_aggregated(output_dir / "noise_multiseed_aggregate.png", rows)
