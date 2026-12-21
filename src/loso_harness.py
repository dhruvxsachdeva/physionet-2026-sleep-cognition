"""Shared, leak-free LOSO harness used by every experiment in results/plan.md.

Rules enforced here:
  * everything label-dependent is fit on training sites only;
  * variance / correlation filters are fit on training rows only;
  * per-site normalisation is label-free (transductive for the target site, stated);
  * bootstrap is patient-level, stratified by site and label.
"""
import os, json, time
import numpy as np
import pandas as pd
from scipy.stats import rankdata, norm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Your own per-patient feature table (one row per recording; see README for the expected columns).
FEATURES = os.environ.get('PHYSIONET_FEATURES', os.path.join(ROOT, 'data', 'patient_features_master.csv'))
RES = os.environ.get('PHYSIONET_RESULTS', os.path.join(ROOT, 'results', 'runs'))
SITES = ['I0002', 'I0006', 'S0001']
META = ['patient_id', 'session', 'site', 'total_epochs', 'label', 'Sex', 'BidsFolder', 'Sex_encoded']
BOOT_SEED, N_BOOT = 12345, 2000

# --- channel aliases -> canonical name (priority order = first non-missing wins) ---
ALIASES = {
    ('EEG', 'EEG'): ['F3-M2', 'C3-M2'],
    ('ECG', 'ECG'): ['EKG', 'ECG-LA'],
    ('EOG', 'EOG'): ['E1-M2', 'E1', 'E2-M1', 'E2-M2'],
    ('EMG', 'CHIN'): ['CHIN1-CHIN2', 'Chin1-Chin2', 'CHIN', 'CHIN1-CHIN3', 'Chin1-Chin3'],
    ('EMG', 'LEG'): ['Right Leg'],          # leg EMG is a different muscle: kept separate
    ('RESP', 'FLOW'): ['AIRFLOW', 'AirFlow', 'NPT', 'Nasal Pressure'],
}
DROP_CH = [('RESP', 'CHEST')]               # 0% populated everywhere


def load(path=None):
    return pd.read_csv(path or FEATURES)


def raw_features(df):
    fc = [c for c in df.columns if c not in META and 'BMI' not in c]
    return df[fc].replace([np.inf, -np.inf], np.nan).astype('float64')


def canonicalise(X):
    """Coalesce site-specific channel columns into canonical ones."""
    out, used = {}, set()
    for (mod, canon), chans in ALIASES.items():
        groups = {}
        for ch in chans:
            pre = f'{mod}_{ch}_'
            for c in X.columns:
                if c.startswith(pre):
                    groups.setdefault(c[len(pre):], []).append(c)
                    used.add(c)
        for rest, cols in groups.items():
            v = X[cols[0]].copy()
            for c in cols[1:]:
                v = v.fillna(X[c])
            out[f'{mod}_{canon}_{rest}'] = v
    for mod, ch in DROP_CH:
        used |= {c for c in X.columns if c.startswith(f'{mod}_{ch}_')}
    rest = X[[c for c in X.columns if c not in used]]
    return pd.concat([rest, pd.DataFrame(out, index=X.index)], axis=1)


def site_norm(X, s, mode):
    X = X.astype('float64')
    if mode == 'none':
        return X.copy()
    Z = X.copy()
    for st in np.unique(s):
        m = s == st
        if mode == 'z':
            Z.loc[m] = (X.loc[m] - X.loc[m].mean()) / (X.loc[m].std() + 1e-8)
        elif mode == 'quantile':
            B = X.loc[m]
            R = B.rank(method='average')
            n = B.notna().sum()
            Z.loc[m] = norm.ppf((R - 0.5) / n.replace(0, np.nan))
        else:
            raise ValueError(mode)
    return Z


def fold_filter(Xtr, var_thr=1e-6, corr_thr=0.95):
    """Variance + |r|>0.95 filter fit on TRAINING rows only (as the baseline did on all rows)."""
    keep = Xtr.columns[(Xtr.var() > var_thr).values]
    A = Xtr[keep].fillna(Xtr[keep].median()).to_numpy(np.float32)
    A = (A - A.mean(0)) / (A.std(0) + 1e-8)
    C = np.abs((A.T @ A) / len(A))
    np.fill_diagonal(C, 0)
    drop = np.zeros(len(keep), bool)
    for j in range(len(keep)):            # same rule as baseline: drop later col of any >thr pair
        if drop[j]:
            continue
        hits = np.where(C[j, j + 1:] > corr_thr)[0] + j + 1
        drop[hits] = True
    return list(keep[~drop])


def available(X, s, target, max_missing=0.10):
    """Columns <=10% missing at the target site (label-free, transductive: which channels the site records)."""
    return list(X.columns[(X.loc[s == target].isna().mean() <= max_missing).values])


# ---------------- metrics ----------------
def auc(y, p):
    r = rankdata(p)
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def site_aucs(y, p, s):
    d = {st: auc(y[s == st], p[s == st]) for st in SITES}
    d['weighted'] = sum(d[st] * (s == st).sum() for st in SITES) / len(y)
    return d


def boot_idx(y, s, B=N_BOOT, seed=BOOT_SEED):
    """Stratified (site x label) patient-level resamples; same indices reused for paired tests."""
    rng = np.random.default_rng(seed)
    strata = [np.where((s == st) & (y == k))[0] for st in SITES for k in (0, 1)]
    return [np.concatenate([rng.choice(g, len(g), replace=True) for g in strata]) for _ in range(B)]


def boot_ci(y, p, s, idx):
    vals = np.array([[site_aucs(y[i], p[i], s[i])[k] for k in SITES + ['weighted']] for i in idx])
    lo, hi = np.percentile(vals, [2.5, 97.5], axis=0)
    return {k: (round(lo[j], 3), round(hi[j], 3)) for j, k in enumerate(SITES + ['weighted'])}


def paired_delta(y, p_new, p_ref, s, idx):
    d = np.array([site_aucs(y[i], p_new[i], s[i])['weighted'] - site_aucs(y[i], p_ref[i], s[i])['weighted'] for i in idx])
    obs = site_aucs(y, p_new, s)['weighted'] - site_aucs(y, p_ref, s)['weighted']
    lo, hi = np.percentile(d, [2.5, 97.5])
    return round(obs, 3), (round(lo, 3), round(hi, 3)), round(float((d <= 0).mean()), 3)


def save(name, desc, df, p, extra, seeds):
    out = os.path.join(RES, name)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'description.txt'), 'w') as f:
        f.write(desc + '\n')
    pd.DataFrame({'patient_id': df.patient_id, 'session': df.session, 'site': df.site,
                  'label': df.label, 'pred': p}).to_csv(os.path.join(out, 'predictions.csv'), index=False)
    extra = dict(extra, seeds=seeds, run_at=time.strftime('%Y-%m-%d %H:%M:%S'))
    with open(os.path.join(out, 'metrics.json'), 'w') as f:
        json.dump(extra, f, indent=2, default=str)
