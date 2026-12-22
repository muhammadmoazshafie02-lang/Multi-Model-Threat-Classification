"""Entry point: runs the full pipeline for one dataset.

Examples
--------
python main.py --dataset phishing --path data/dataset_phishing.csv
python main.py --dataset malware  --path data/drebin-215-dataset-5560malware-9476-benign.csv
python main.py --dataset ids2018  --path data/Friday-02-03-2018_TrafficForML_CICFlowMeter.csv
python main.py --dataset ids2018  --path data/<file>.csv --multiclass
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless: figures are saved, not shown

from benchmark import ModelBenchmark, to_markdown
from data_manager import DATASETS, DataSetManager
from visualizer import Visualizer


def parse_args():
    ap = argparse.ArgumentParser(description="Multi-model classification benchmark")
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--path", required=True, help="Path to the dataset CSV")
    ap.add_argument("--outdir", default="outputs")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--multiclass", action="store_true", help="IDS2018 only: keep attack categories")
    ap.add_argument("--sample", type=int, default=None, help="Stratified row cap for large files")
    return ap.parse_args()


def main():
    a = parse_args()
    out = Path(a.outdir) / a.dataset
    out.mkdir(parents=True, exist_ok=True)

    # 1. Load, inspect, clean
    dm = DataSetManager(a.dataset, a.path, a.seed, a.test_size, a.multiclass, a.sample)
    dm.load()
    dm.inspect()
    dm.clean()

    # 2. Split first, so every statistic below comes from training data only
    dm.split()

    # 3. EDA
    viz = Visualizer(out / "figures")
    viz.plot_class_balance(dm.y, dm.class_names)
    viz.plot_correlation_heatmap(dm.X_train, dm.y_train)
    viz.plot_feature_by_class(dm.X_train, dm.y_train, dm.class_names)
    outliers = dm.outlier_summary()
    viz.plot_outliers(outliers)
    outliers.round(2).to_csv(out / "outlier_summary.csv", header=["pct_outside_1.5_IQR"])

    # 4. Train and evaluate on the identical split
    bench = ModelBenchmark(dm, a.seed)
    table = bench.run()

    # 5. Results and diagnostics
    table.to_csv(out / "results.csv")
    (out / "results.md").write_text(to_markdown(table.round(4)), encoding="utf-8")
    with open(out / "classification_reports.txt", "w", encoding="utf-8") as f:
        for name, rep in bench.reports.items():
            f.write(f"=== {name} ===\n{rep}\n")
    viz.plot_confusion_matrices(bench.confusion, dm.class_names)
    viz.plot_model_comparison(table)
    viz.plot_train_test_gap(table)

    sweep = bench.depth_sweep()
    sweep.to_csv(out / "decision_tree_depth_sweep.csv", index=False)
    viz.plot_depth_curve(sweep)
    for name in ("Decision Tree (full)", "Random Forest"):
        imp = bench.feature_importance(name)
        imp.head(20).to_csv(out / f"importance_{name.replace(' ', '_').replace('(', '').replace(')', '')}.csv")
        viz.plot_feature_importance(imp, name)

    print("\n" + to_markdown(table.round(4)))
    if bench.notes:
        print("\nNotes:", bench.notes)
    print(f"\nAll outputs saved under: {out.resolve()}")


if __name__ == "__main__":
    main()
