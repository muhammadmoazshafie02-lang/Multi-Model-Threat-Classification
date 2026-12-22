"""ModelBenchmark: trains and evaluates several scikit-learn classifiers on one shared split."""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_recall_fscore_support)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

TRAIN_EVAL_CAP = 20_000   # rows used to score the training set (keeps KNN/SVC fast)
SVC_MAX_TRAIN = 30_000    # SVC is O(n^2); skipped above this size


class ModelBenchmark:
    def __init__(self, dm, random_state: int = 42):
        self.dm = dm
        self.rs = random_state
        self.models: dict = {}
        self.metrics: dict = {}
        self.confusion: dict = {}
        self.reports: dict = {}
        self.notes: dict = {}
        self.n_classes = len(dm.class_names)
        self.avg = "binary" if self.n_classes == 2 else "weighted"

    # ---------------------------------------------------------------- models
    def _pipe(self, clf, scale=True) -> Pipeline:
        return Pipeline([("prep", self.dm.make_preprocessor(scale=scale)), ("clf", clf)])

    def build_models(self) -> dict:
        rs = self.rs
        m = {
            "LogReg (scaled)": self._pipe(LogisticRegression(max_iter=2000, random_state=rs)),
            "LogReg (no scaling)": self._pipe(LogisticRegression(max_iter=2000, random_state=rs), scale=False),
            "KNN (k=3)": self._pipe(KNeighborsClassifier(n_neighbors=3, n_jobs=-1)),
            "KNN (k=15)": self._pipe(KNeighborsClassifier(n_neighbors=15, n_jobs=-1)),
            "Decision Tree (full)": self._pipe(DecisionTreeClassifier(random_state=rs), scale=False),
            "Decision Tree (depth=5)": self._pipe(DecisionTreeClassifier(max_depth=5, random_state=rs), scale=False),
            "Random Forest": self._pipe(RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=rs), scale=False),
            "Gradient Boosting": self._pipe(HistGradientBoostingClassifier(random_state=rs), scale=False),
        }
        if len(self.dm.X_train) <= SVC_MAX_TRAIN:
            m["SVC (RBF)"] = self._pipe(SVC(kernel="rbf", random_state=rs))
        else:
            print(f"SVC skipped: {len(self.dm.X_train):,} training rows > {SVC_MAX_TRAIN:,}")
        self.models = m
        return m

    # ------------------------------------------------------------ evaluation
    def _train_subset(self):
        Xtr, ytr = self.dm.X_train, self.dm.y_train
        if len(Xtr) <= TRAIN_EVAL_CAP:
            return Xtr, ytr
        idx = np.random.RandomState(self.rs).choice(len(Xtr), TRAIN_EVAL_CAP, replace=False)
        return Xtr.iloc[idx], ytr.iloc[idx]

    def evaluate(self, name: str, model: Pipeline):
        dm = self.dm
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            t0 = time.perf_counter()
            model.fit(dm.X_train, dm.y_train)
            fit_time = time.perf_counter() - t0
        if any(issubclass(w.category, ConvergenceWarning) for w in caught):
            self.notes[name] = "did not fully converge"

        pred = model.predict(dm.X_test)
        Xs, ys = self._train_subset()
        train_pred = model.predict(Xs)

        p, r, f1, _ = precision_recall_fscore_support(dm.y_test, pred, average=self.avg, zero_division=0)
        cm = confusion_matrix(dm.y_test, pred, labels=range(self.n_classes))
        row = {
            "Train Acc": accuracy_score(ys, train_pred),
            "Test Acc": accuracy_score(dm.y_test, pred),
            "Accuracy": accuracy_score(dm.y_test, pred),
            "Precision": p, "Recall": r, "F1": f1,
            "Macro F1": f1_score(dm.y_test, pred, average="macro", zero_division=0),
            "Fit time (s)": fit_time,
        }
        row["Gap"] = row["Train Acc"] - row["Test Acc"]
        if self.n_classes == 2:
            tn, fp, fn, tp = cm.ravel()
            row["FP"], row["FN"] = int(fp), int(fn)
        self.metrics[name] = row
        self.confusion[name] = cm
        self.reports[name] = classification_report(
            dm.y_test, pred, target_names=dm.class_names, zero_division=0)

    def run(self):
        if not self.models:
            self.build_models()
        for name, model in self.models.items():
            print(f"Training {name} ...", flush=True)
            self.evaluate(name, model)
        return self.results_table()

    def results_table(self) -> pd.DataFrame:
        t = pd.DataFrame(self.metrics).T
        t.index.name = "Model"
        t = t.sort_values("F1", ascending=False)
        t.insert(0, "Rank (F1)", range(1, len(t) + 1))
        return t

    # ------------------------------------------------------- extra analyses
    def depth_sweep(self, depths=(1, 2, 3, 5, 8, 12, 20, None)) -> pd.DataFrame:
        """Train/test accuracy of a Decision Tree across max_depth values."""
        dm, rows = self.dm, []
        Xs, ys = self._train_subset()
        for d in depths:
            pipe = self._pipe(DecisionTreeClassifier(max_depth=d, random_state=self.rs), scale=False)
            pipe.fit(dm.X_train, dm.y_train)
            actual = pipe.named_steps["clf"].get_depth()
            rows.append({"max_depth": "None" if d is None else d, "Depth": actual if d is None else d,
                         "Train Acc": accuracy_score(ys, pipe.predict(Xs)),
                         "Test Acc": accuracy_score(dm.y_test, pipe.predict(dm.X_test))})
        return pd.DataFrame(rows)

    def feature_importance(self, name: str) -> pd.Series:
        model = self.models[name]
        names = model[:-1].get_feature_names_out()
        imp = model.named_steps["clf"].feature_importances_
        return pd.Series(imp, index=names).sort_values(ascending=False)


def to_markdown(df: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    """Tiny DataFrame -> Markdown table (avoids the optional 'tabulate' dependency)."""
    d = df.reset_index()
    head = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "|" + "|".join(["---"] * len(d.columns)) + "|"
    body = ["| " + " | ".join(floatfmt.format(v) if isinstance(v, float) else str(v) for v in row) + " |"
            for row in d.itertuples(index=False)]
    return "\n".join([head, sep, *body])
