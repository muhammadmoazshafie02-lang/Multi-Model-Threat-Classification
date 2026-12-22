"""Visualizer: EDA and diagnostic plots (Matplotlib/Seaborn), saved to a figures directory."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


class Visualizer:
    def __init__(self, outdir: str = "outputs/figures", show: bool = False):
        self.outdir = Path(outdir)
        self.outdir.mkdir(parents=True, exist_ok=True)
        self.show = show
        sns.set_theme(style="whitegrid", context="notebook")

    def _finish(self, fig, filename: str):
        fig.tight_layout()
        fig.savefig(self.outdir / filename, dpi=150, bbox_inches="tight")
        if self.show:
            plt.show()
        plt.close(fig)

    # ------------------------------------------------------------------ EDA
    def plot_class_balance(self, y, class_names, filename="01_class_balance.png"):
        counts = pd.Series(y).value_counts().sort_index()
        labels = [class_names[i] for i in counts.index]
        fig, ax = plt.subplots(figsize=(max(5, 0.9 * len(labels) + 3), 4))
        ax.bar(labels, counts.values, color=sns.color_palette("deep", len(labels)))
        for i, v in enumerate(counts.values):
            ax.text(i, v, f"{v:,}\n({v / counts.sum():.1%})", ha="center", va="bottom", fontsize=9)
        ax.set_title("Class distribution")
        ax.set_ylabel("Samples")
        ax.set_ylim(0, counts.max() * 1.18)
        if len(labels) > 4:
            plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        self._finish(fig, filename)

    def plot_correlation_heatmap(self, X, y, top_n=20, filename="02_correlation_heatmap.png"):
        Xn = X.select_dtypes(include=np.number)
        top = Xn.corrwith(pd.Series(y, index=Xn.index)).abs().sort_values(ascending=False).head(top_n).index
        corr = Xn[top].corr()
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(corr, cmap="coolwarm", center=0, vmin=-1, vmax=1,
                    annot=len(top) <= 12, fmt=".2f", ax=ax, square=True)
        ax.set_title(f"Correlation among the {len(top)} features most correlated with the target")
        self._finish(fig, filename)

    def plot_feature_by_class(self, X, y, class_names, n=4, filename="03_feature_distributions.png"):
        Xn = X.select_dtypes(include=np.number)
        top = Xn.corrwith(pd.Series(y, index=Xn.index)).abs().sort_values(ascending=False).head(n).index
        labels = pd.Series(y, index=Xn.index).map(lambda i: class_names[i])
        cols = 2
        rows = int(np.ceil(len(top) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(11, 3.6 * rows))
        for ax, col in zip(np.atleast_1d(axes).ravel(), top):
            s = Xn[col]
            lo, hi = s.quantile(0.01), s.quantile(0.99)  # clip tails for readability only
            d = pd.DataFrame({col: s.clip(lo, hi), "class": labels})
            sns.histplot(data=d, x=col, hue="class", bins=40, stat="density",
                         common_norm=False, element="step", ax=ax)
            ax.set_title(col)
        self._finish(fig, filename)

    def plot_outliers(self, outlier_pct: pd.Series, filename="04_outliers.png"):
        fig, ax = plt.subplots(figsize=(8, 5))
        outlier_pct[::-1].plot.barh(ax=ax, color=sns.color_palette("deep")[3])
        ax.set_xlabel("% of training values outside 1.5 x IQR")
        ax.set_title("Features with the most outliers")
        self._finish(fig, filename)

    # ---------------------------------------------------------- diagnostics
    def plot_confusion_matrices(self, confusion: dict, class_names, filename="05_confusion_matrices.png"):
        names = list(confusion)
        ncols = 3
        nrows = int(np.ceil(len(names) / ncols))
        size = max(3.6, 0.5 * len(class_names) + 2)
        fig, axes = plt.subplots(nrows, ncols, figsize=(size * ncols, size * nrows))
        flat = np.atleast_1d(axes).ravel()
        for ax, name in zip(flat, names):
            cm = confusion[name]
            norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
            sns.heatmap(norm, annot=cm, fmt="d", cmap="Blues", cbar=False, vmin=0, vmax=1,
                        xticklabels=class_names, yticklabels=class_names, ax=ax)
            ax.set_title(name, fontsize=10)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
        for ax in flat[len(names):]:
            ax.axis("off")
        self._finish(fig, filename)

    def plot_model_comparison(self, table: pd.DataFrame, filename="06_model_comparison.png"):
        metrics = ["Accuracy", "Precision", "Recall", "F1"]
        long = table.reset_index().melt(id_vars="Model", value_vars=metrics,
                                        var_name="Metric", value_name="Score")
        fig, ax = plt.subplots(figsize=(12, 5))
        sns.barplot(data=long, x="Model", y="Score", hue="Metric", ax=ax)
        ax.set_ylim(max(0, long["Score"].min() - 0.05), 1.0)
        ax.set_title("Test-set metrics by model")
        plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
        self._finish(fig, filename)

    def plot_train_test_gap(self, table: pd.DataFrame, filename="07_train_vs_test.png"):
        d = table.reset_index().melt(id_vars="Model", value_vars=["Train Acc", "Test Acc"],
                                     var_name="Split", value_name="Score")
        fig, ax = plt.subplots(figsize=(12, 5))
        sns.barplot(data=d, x="Model", y="Score", hue="Split", ax=ax)
        ax.set_ylabel("Accuracy")
        ax.set_ylim(max(0, d["Score"].min() - 0.05), 1.005)
        ax.set_title("Train vs test accuracy (over/underfitting check)")
        plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
        self._finish(fig, filename)

    def plot_depth_curve(self, sweep: pd.DataFrame, filename="08_decision_tree_depth.png"):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(sweep["Depth"], sweep["Train Acc"], marker="o", label="Train")
        ax.plot(sweep["Depth"], sweep["Test Acc"], marker="o", label="Test")
        ax.set_xlabel("max_depth (last point = unconstrained)")
        ax.set_ylabel("Accuracy")
        ax.set_title("Decision tree: depth vs accuracy")
        ax.legend()
        self._finish(fig, filename)

    def plot_feature_importance(self, importance: pd.Series, model_name: str, top=15, filename=None):
        filename = filename or f"09_importance_{model_name.lower().replace(' ', '_').replace('(', '').replace(')', '').replace('=', '')}.png"
        top_imp = importance.head(top)[::-1]
        fig, ax = plt.subplots(figsize=(8, 5.5))
        top_imp.plot.barh(ax=ax, color=sns.color_palette("deep")[2])
        ax.set_title(f"Top {len(top_imp)} feature importances: {model_name}")
        self._finish(fig, filename)
