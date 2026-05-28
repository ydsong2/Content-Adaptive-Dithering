from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adaptive_dither import figures, pipeline

DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
TABLE_DIR = ROOT / "output" / "tables"
PRIMARY_IMAGE = DATA_DIR / "test_image1.jpg"


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    print("Evaluating dataset ...")
    results = pipeline.evaluate_dataset(str(DATA_DIR), sensitivity_multiplier=1.5)
    csv_path = TABLE_DIR / "results_table.csv"
    results.to_csv(csv_path, index=False)
    print(results.to_string(index=False))
    print(f"  -> {csv_path}")

    print("Generating figures ...")
    figures.save_pipeline_figure(str(PRIMARY_IMAGE), str(FIG_DIR / "pipeline_figure.png"))
    figures.save_ablation_maps(str(PRIMARY_IMAGE), str(FIG_DIR / "ablation_maps.png"))
    figures.save_canny_comparison(str(PRIMARY_IMAGE), str(FIG_DIR / "canny_comparison.png"))
    figures.save_sensitivity_sweep(str(PRIMARY_IMAGE), str(FIG_DIR / "sweep_graph.png"))
    figures.generate_dataset_grid(str(DATA_DIR), str(FIG_DIR / "dataset_grid.png"))
    print("Done.")


if __name__ == "__main__":
    main()
