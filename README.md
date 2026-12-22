# Cybersecurity Threat Classification

A comparative analysis of machine learning classifiers for three cybersecurity problems: phishing website detection, Android malware detection and network intrusion detection. The project is written in Python with an object-oriented design and a leak-free scikit-learn pipeline.

Semester project for **Programming for Artificial Intelligence**, section BSAI-3B, FAST NUCES (BS Artificial Intelligence).

## Overview

Each dataset is a binary classification task in which the positive class is the threat. The same stratified train/test split is used for every model, so the comparison is fair. Models are evaluated with accuracy, precision, recall, F1-score and confusion matrices, and the report analyses overfitting, feature scaling and class imbalance.

## Datasets

| Dataset | Task | Rows used | Source |
|---|---|---|---|
| Web Page Phishing Detection | Phishing vs legitimate URL | 11,256 (after removing duplicates) | [Kaggle](https://www.kaggle.com/datasets/shashwatwork/web-page-phishing-detection-dataset) |
| Android Malware (Drebin-215) | Malware vs benign app | 7,261 unique apps | [Kaggle](https://www.kaggle.com/datasets/shashwatwork/android-malware-dataset-for-machine-learning) |
| CSE-CIC-IDS2018 (file `02-14-2018.csv`) | Malicious vs benign network flow | 150,000 (stratified sample) | [Kaggle](https://www.kaggle.com/datasets/solarmainframe/ids-intrusion-csv) |

The datasets are not included in this repository. Download them from Kaggle and place the CSV files in the `data/` folder.

## Models compared

- Logistic Regression, with and without feature scaling
- K-Nearest Neighbors, with k = 3 and k = 15
- Decision Tree, full depth and depth 5, plus a depth sweep to inspect overfitting
- Random Forest (200 trees)
- Gradient Boosting and SVC (RBF) as bonus models (SVC is skipped on IDS2018 because of its size)

## Results summary

Best model on each dataset by F1-score (held-out test set):

| Dataset | Best model | Accuracy | Recall | F1 |
|---|---|---|---|---|
| Phishing | Gradient Boosting | 0.9654 | 0.9621 | 0.9647 |
| Android malware | Gradient Boosting | 0.9787 | 0.9302 | 0.9538 |
| IDS2018 | Gradient Boosting | 1.0000 | 1.0000 | 1.0000 |

Main findings:

- Tree ensembles (Gradient Boosting and Random Forest) gave the strongest results; unconstrained decision trees overfit.
- Feature scaling mattered most for Logistic Regression (phishing accuracy rose from 0.8126 to 0.9405).
- On the imbalanced malware data, accuracy overstated performance, so recall and F1 are better guides.
- The IDS2018 file is almost perfectly separable, so differences between models are a handful of flows and should not be over-interpreted.

The full tables, figures and discussion are in `Project_Report.pdf`.

## Project structure

```
.
├── main.py                 Execution script (command-line entry point)
├── data_manager.py         DataSetManager: load, inspect, clean, split, preprocess
├── visualizer.py           Visualizer: EDA and diagnostic plots
├── benchmark.py            ModelBenchmark: train and evaluate all models
├── demo_notebook.ipynb     Step-by-step demonstration notebook
├── Project_Report.pdf      Project report (also available as .docx)
├── Presentation.html       Project presentation (open in a browser)
├── requirements.txt        Python dependencies
├── outputs/                Result tables and figures for each dataset
└── data/                   Place the downloaded CSV files here (not tracked)
```

## Getting started

Requirements: Python 3.10 or later.

```bash
pip install -r requirements.txt
```

Download the datasets from Kaggle, place the CSV files in `data/`, then run one command per dataset:

```bash
python main.py --dataset phishing --path data/dataset_phishing.csv
python main.py --dataset malware  --path data/drebin-215-dataset-5560malware-9476-benign.csv
python main.py --dataset ids2018  --path data/02-14-2018.csv
```

Useful options:

- `--outdir <folder>` saves results to a different folder, so earlier runs are not overwritten.
- `--multiclass` (IDS2018 only) keeps the individual attack categories instead of benign versus malicious.
- `--sample <n>` changes the stratified sample size for large files (default 150,000 for IDS2018).
- `--seed` and `--test-size` change the random seed (default 42) and the test fraction (default 0.2).

To follow the analysis step by step, open `demo_notebook.ipynb` in Jupyter or VS Code, set `DATASET` and `PATH` in the first code cell, and run all cells.

## Output

Each run writes to `outputs/<dataset>/`:

- `results.csv` and `results.md`: the comparison table for all models
- `classification_reports.txt`: per-class precision, recall and F1
- `decision_tree_depth_sweep.csv`, `importance_*.csv` and `outlier_summary.csv`
- `figures/`: class balance, correlation heatmap, feature distributions, outliers, confusion matrices, model comparison, train versus test accuracy, depth curve and feature importances

## Methodology notes

- Duplicates, infinite values and constant columns are removed before splitting. These steps use no statistics from the data, so they cannot leak information.
- Median imputation, standard scaling and encoding live inside each model's scikit-learn `Pipeline`, so they are fitted on training data only.
- Scaling is applied to Logistic Regression, KNN and SVC; tree-based models are trained without scaling.
- All models use the same stratified 80/20 split with `random_state=42`.

## Limitations

- Each result comes from one train/test split, without cross-validation or hyperparameter tuning, so small differences between models are not conclusive.
- The IDS2018 results come from a single daily file (FTP and SSH brute-force traffic) and will probably not generalise to other attacks.
- The phishing models use features that depend on external services (for example `google_index` and `page_rank`), so they cannot classify a raw URL on their own.

## Authors:

- Muhammad Moaz Shafie (25F-0029)
- Sahrish Batool (25F-0038)

## Supervisor: 
- Riyan Athar

## Acknowledgements and licence

This is an educational project. The datasets belong to their respective authors and are subject to the licences stated on their Kaggle pages. The CSE-CIC-IDS2018 data was created by the Canadian Institute for Cybersecurity and the Communications Security Establishment.