"""Leakage audit: the same leave-one-site-out (LOSO) models, with feature selection done in two ways.

LEAKY  top-50 features are chosen ONCE, on all patients (including the held-out site's labels), then LOSO runs.
       This is what the first version of the project did, and it inflated the AUC.
CLEAN  top-50 features are re-chosen inside every LOSO fold, from the training sites only.

The label-free variance (> 1e-6) and correlation (|r| > 0.95) filters are fit on all patients by default, as in the
original audit. --filters-in-fold fits them on the training sites too (this is what E0 in run_experiments.py does).
Site harmonisation is a per-site z-score of every feature (label-free, uses the target site's own feature statistics).

Usage:
  python src/leakage_audit.py --features path/to/patient_features.csv [--out results/leakage_audit_results.csv]
         [--filters-in-fold] [--k 50]
LightGBM is used if installed; otherwise that row is skipped.
"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loso_harness import META, fold_filter, site_norm  # noqa: E402

warnings.filterwarnings("ignore")
try:
    import lightgbm as lgb
except ImportError:
    lgb = None


def global_filter(X):
    """Variance + |r| > 0.95 filter on ALL rows (label-free, but it does see the held-out site)."""
    X = X.loc[:, X.var() > 1e-6]
    c = X.fillna(X.median()).corr().abs()
    upper = c.where(np.triu(np.ones(c.shape), 1).astype(bool))
    return X.drop(columns=[k for k in upper.columns if (upper[k] > 0.95).any()])


def select_top_k(Xtr, ytr, k):
    """Top-k columns by random-forest importance, fit on the rows given."""
    imp = SimpleImputer(strategy="median").fit(Xtr)
    rf = RandomForestClassifier(300, class_weight="balanced", n_jobs=-1, random_state=0)
    rf.fit(imp.transform(Xtr), ytr)
    return list(Xtr.columns[np.argsort(rf.feature_importances_)[::-1][:k]])


def models():
    m = {
        "RF": lambda: make_pipeline(SimpleImputer(strategy="median"),
                                    RandomForestClassifier(500, class_weight="balanced", n_jobs=-1, random_state=0)),
        "ExtraTrees": lambda: make_pipeline(SimpleImputer(strategy="median"),
                                            ExtraTreesClassifier(500, class_weight="balanced", n_jobs=-1,
                                                                 random_state=0, min_samples_leaf=3)),
        "LogReg_L2": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                           LogisticRegression(C=0.02, max_iter=2000)),
    }
    if lgb is not None:
        m["LightGBM"] = lambda: make_pipeline(SimpleImputer(strategy="median"), lgb.LGBMClassifier(
            n_estimators=200, learning_rate=0.03, num_leaves=7, min_child_samples=20, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.5, reg_lambda=5, verbose=-1, random_state=0))
    return m


def run(X, y, s, leaky, tag, harmonise, filters_in_fold, k):
    sites = np.unique(s)
    preds = {n: np.zeros(len(y)) for n in models()}
    if leaky:
        cols_all = select_top_k(site_norm(X, s, "z") if harmonise else X, y, k)   # <- sees every label: the leak
    for st in sites:
        tr, te = s != st, s == st
        Xs = X[fold_filter(X.loc[tr])] if filters_in_fold else X
        Z = site_norm(Xs, s, "z") if harmonise else Xs
        cols = [c for c in cols_all if c in Z.columns] if leaky else select_top_k(Z.loc[tr], y[tr], k)
        for name, make in models().items():
            m = make().fit(Z.loc[tr, cols], y[tr])
            preds[name][te] = m.predict_proba(Z.loc[te, cols])[:, 1]
    ens = np.zeros(len(y))
    for st in sites:   # rank-average ensemble, ranks taken within the held-out site
        te = s == st
        ens[te] = np.mean([rankdata(p[te]) / te.sum() for p in preds.values()], axis=0)
    preds["Ensemble(rank-avg)"] = ens
    rows = []
    for name, p in preds.items():
        row = {"run": tag, "model": name}
        for st in sites:
            row[st] = round(roc_auc_score(y[s == st], p[s == st]), 3)
        row["weighted"] = round(float(sum(row[st] * (s == st).sum() for st in sites) / len(y)), 3)
        rows.append(row)
        print(row, flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", required=True, help="CSV with columns patient_id, site, label and numeric features")
    ap.add_argument("--out", default="leakage_audit_results.csv")
    ap.add_argument("--filters-in-fold", action="store_true", help="fit variance/correlation filters on training sites only")
    ap.add_argument("--k", type=int, default=50, help="number of features selected")
    a = ap.parse_args()

    df = pd.read_csv(a.features)
    feats = [c for c in df.columns if c not in META and "BMI" not in c]
    X = df[feats].replace([np.inf, -np.inf], np.nan).astype("float64")
    y, s = df.label.astype(int).values, df.site.astype(str).values
    if not a.filters_in_fold:
        X = global_filter(X)
        print("features after filter", X.shape[1], flush=True)
    where = "filters in fold" if a.filters_in_fold else "filters on all patients"
    rows = []
    rows += run(X, y, s, True, f"LEAKY selection, site z-score ({where})", True, a.filters_in_fold, a.k)
    rows += run(X, y, s, False, f"CLEAN nested selection, site z-score ({where})", True, a.filters_in_fold, a.k)
    rows += run(X, y, s, False, f"CLEAN nested selection, no harmonisation ({where})", False, a.filters_in_fold, a.k)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
