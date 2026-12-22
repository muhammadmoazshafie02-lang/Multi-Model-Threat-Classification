"""DataSetManager: loading, inspection, cleaning, splitting and leak-free preprocessing.

Supports the three recommended datasets through a small config registry:
  - phishing : Web Page Phishing Detection (dataset_phishing.csv)
  - malware  : Android Malware / Drebin-215 (drebin-215-dataset-...csv)
  - ids2018  : CSE-CIC-IDS2018 daily CSV (binary by default, optional multi-class)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass(frozen=True)
class DatasetConfig:
    """Dataset-specific settings (kept out of the class logic)."""
    target: str
    drop_cols: tuple = ()
    label_map: Optional[dict] = None      # explicit string -> int mapping
    benign_label: Optional[str] = None    # used for binary framing of multi-class labels
    na_tokens: tuple = ()
    coerce_numeric: bool = False          # force feature columns to numeric
    default_sample: Optional[int] = None  # stratified down-sampling for very large files


DATASETS = {
    "phishing": DatasetConfig(
        target="status", drop_cols=("url",),
        label_map={"legitimate": 0, "phishing": 1}),
    "malware": DatasetConfig(
        target="class", label_map={"B": 0, "S": 1}, na_tokens=("?",),
        coerce_numeric=True),
    "ids2018": DatasetConfig(
        target="Label", benign_label="Benign", coerce_numeric=True,
        drop_cols=("Timestamp", "Flow ID", "Src IP", "Dst IP", "Src Port"),
        default_sample=150_000),
}


class DataSetManager:
    """Owns the data lifecycle: load -> inspect -> clean -> split -> preprocess."""

    MIN_CLASS_COUNT = 10  # classes rarer than this cannot be stratified and are dropped

    def __init__(self, dataset: str, path: str, random_state: int = 42,
                 test_size: float = 0.2, multiclass: bool = False,
                 sample_n: Optional[int] = None):
        if dataset not in DATASETS:
            raise ValueError(f"Unknown dataset '{dataset}'. Choose from {list(DATASETS)}")
        self.name = dataset
        self.cfg = DATASETS[dataset]
        self.path = path
        self.random_state = random_state
        self.test_size = test_size
        self.multiclass = multiclass
        self.sample_n = sample_n if sample_n is not None else self.cfg.default_sample

        self.raw: Optional[pd.DataFrame] = None
        self.X = self.y = None
        self.X_train = self.X_test = self.y_train = self.y_test = None
        self.class_names: list = []
        self.numeric_cols: list = []
        self.categorical_cols: list = []
        self.cleaning_log: dict = {}

    # ------------------------------------------------------------------ load
    def load(self) -> pd.DataFrame:
        """Read the CSV with pandas and apply dataset-specific parsing."""
        cfg = self.cfg
        df = pd.read_csv(self.path, low_memory=False, na_values=list(cfg.na_tokens))
        df.columns = df.columns.str.strip()
        if cfg.target not in df.columns:
            raise KeyError(f"Target column '{cfg.target}' not found. Columns: {list(df.columns)[:10]}...")
        df[cfg.target] = df[cfg.target].astype(str).str.strip()
        df = df[df[cfg.target] != cfg.target]  # repeated header rows inside IDS2018 files
        df = df.drop(columns=[c for c in cfg.drop_cols if c in df.columns])
        if cfg.coerce_numeric:
            feats = [c for c in df.columns if c != cfg.target]
            df[feats] = df[feats].apply(pd.to_numeric, errors="coerce")
        self.raw = df.reset_index(drop=True)
        return self.raw

    # --------------------------------------------------------------- inspect
    def inspect(self) -> dict:
        """Print and return shape, dtypes, missing/infinite values, duplicates, class balance."""
        df, tgt = self.raw, self.cfg.target
        num = df.select_dtypes(include=np.number)
        miss = df.isna().sum()
        summary = {
            "rows": len(df), "columns": df.shape[1],
            "numeric_features": num.shape[1],
            "categorical_features": df.shape[1] - num.shape[1] - 1,
            "missing_cells": int(miss.sum()),
            "columns_with_missing": int((miss > 0).sum()),
            "infinite_cells": int(np.isinf(num).sum().sum()),
            "duplicate_rows": int(df.duplicated().sum()),
            "class_counts": df[tgt].value_counts(),
        }
        print(f"Shape: {df.shape}")
        for k in ("numeric_features", "categorical_features", "missing_cells",
                  "columns_with_missing", "infinite_cells", "duplicate_rows"):
            print(f"{k.replace('_', ' ').capitalize()}: {summary[k]}")
        if summary["missing_cells"]:
            print("Top missing columns:\n", miss[miss > 0].sort_values(ascending=False).head(5))
        print("Class distribution (raw labels):\n", summary["class_counts"])
        return summary

    # ----------------------------------------------------------------- clean
    def clean(self):
        """Deterministic, statistics-free cleaning (safe to do before splitting)."""
        cfg, rs = self.cfg, self.random_state
        df = self.raw.copy()
        log = {"rows_raw": len(df)}

        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.dropna(subset=[cfg.target])
        n = len(df)
        df = df.drop_duplicates()
        log["duplicates_removed"] = n - len(df)

        # Target encoding
        t = df[cfg.target]
        if cfg.label_map:
            y = t.map(cfg.label_map)
            keep = y.notna()
            df, y = df[keep], y[keep].astype(int)
            self.class_names = [k for k, _ in sorted(cfg.label_map.items(), key=lambda kv: kv[1])]
        elif cfg.benign_label and not self.multiclass:
            y = (t != cfg.benign_label).astype(int)
            self.class_names = ["Benign", "Malicious"]
        else:
            codes, uniques = pd.factorize(t, sort=True)
            y = pd.Series(codes, index=df.index)
            self.class_names = [str(u) for u in uniques]

        # Drop classes too rare to stratify (multi-class only)
        counts = y.value_counts()
        rare = counts[counts < self.MIN_CLASS_COUNT].index
        if len(rare):
            log["rare_classes_dropped"] = [self.class_names[i] for i in rare]
            keep = ~y.isin(rare)
            df, y = df[keep], y[keep]
            remap = {old: new for new, old in enumerate(sorted(y.unique()))}
            self.class_names = [self.class_names[o] for o in sorted(remap)]
            y = y.map(remap)

        # Stratified down-sampling for very large files
        if self.sample_n and len(df) > self.sample_n:
            df, _, y, _ = train_test_split(df, y, train_size=self.sample_n,
                                           stratify=y, random_state=rs)
            log["sampled_to"] = self.sample_n

        X = df.drop(columns=[cfg.target])
        all_nan = X.columns[X.isna().all()]
        const = X.columns[X.nunique(dropna=True) <= 1]
        drop = sorted(set(all_nan) | set(const))
        X = X.drop(columns=drop)
        log["constant_or_empty_columns_dropped"] = len(drop)

        self.X, self.y = X.reset_index(drop=True), y.reset_index(drop=True)
        log["rows_clean"], log["features"] = len(self.X), self.X.shape[1]
        self.cleaning_log = log
        print("Cleaning log:", log)
        return self.X, self.y

    # ----------------------------------------------------------------- split
    def split(self):
        """Stratified train/test split with a fixed random_state."""
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=self.test_size,
            random_state=self.random_state, stratify=self.y)
        self.numeric_cols = self.X_train.select_dtypes(include=np.number).columns.tolist()
        self.categorical_cols = [c for c in self.X_train.columns if c not in self.numeric_cols]
        print(f"Train: {self.X_train.shape}  Test: {self.X_test.shape}")
        return self.X_train, self.X_test, self.y_train, self.y_test

    # ---------------------------------------------------------- preprocessing
    def make_preprocessor(self, scale: bool = True) -> ColumnTransformer:
        """Unfitted ColumnTransformer. Placed inside a Pipeline, it is fitted on
        training data only, which prevents leakage into the test set.

        numeric: median imputation (+ StandardScaler if scale)
        categorical: most-frequent imputation + OneHotEncoder
        """
        num_steps = [("impute", SimpleImputer(strategy="median"))]
        if scale:
            num_steps.append(("scale", StandardScaler()))
        parts = []
        if self.numeric_cols:
            parts.append(("num", Pipeline(num_steps), self.numeric_cols))
        if self.categorical_cols:
            parts.append(("cat", Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]), self.categorical_cols))
        return ColumnTransformer(parts, verbose_feature_names_out=False)

    # --------------------------------------------------------------- outliers
    def outlier_summary(self, top: int = 15) -> pd.Series:
        """Share of training values outside 1.5*IQR per numeric feature."""
        Xn = self.X_train[self.numeric_cols]
        q1, q3 = Xn.quantile(0.25), Xn.quantile(0.75)
        iqr = q3 - q1
        mask = (Xn < q1 - 1.5 * iqr) | (Xn > q3 + 1.5 * iqr)
        pct = (mask.mean() * 100).where(iqr > 0, 0.0)
        return pct.sort_values(ascending=False).head(top)
