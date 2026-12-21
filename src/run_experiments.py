"""Leave-one-site-out experiments E0, E2, E5 and E7 (protocol in README).  Usage:  python src/run_experiments.py E0 E2 E5 E7
Every experiment writes <PHYSIONET_RESULTS>/<name>/{description.txt, predictions.csv, metrics.json}.
predictions.csv holds per-patient predictions: keep it local, never publish it.
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loso_harness import *  # noqa: F401,F403
import warnings; warnings.filterwarnings('ignore')
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

DF = load()
y = DF.label.astype(int).values
s = DF.site.values
IDX = boot_idx(y, s)
_filter_cache = {}


def cached_filter(key, X, tr):
    if key not in _filter_cache:
        _filter_cache[key] = fold_filter(X.loc[tr])
    return _filter_cache[key]


# ---------- E0-style RF pipeline ----------
def rf_select(Xtr, ytr, k=50, seed=0):
    imp = SimpleImputer(strategy='median').fit(Xtr)
    rf = RandomForestClassifier(300, class_weight='balanced', n_jobs=-1, random_state=seed).fit(imp.transform(Xtr), ytr)
    return list(Xtr.columns[np.argsort(rf.feature_importances_)[::-1][:k]])


def rf_pipeline(X, norm_mode, tag, use_avail=False, seed=0, ylab=None):
    ylab = y if ylab is None else ylab
    Z = site_norm(X, s, norm_mode)
    p = np.zeros(len(y)); info = {}
    for st in SITES:
        tr, te = s != st, s == st
        cols = cached_filter((tag, st), X, tr)
        if use_avail:
            av = set(available(X, s, st)); cols = [c for c in cols if c in av]
        sel = rf_select(Z.loc[tr, cols], ylab[tr], seed=seed)
        m = make_pipeline(SimpleImputer(strategy='median'),
                          RandomForestClassifier(500, class_weight='balanced', n_jobs=-1, random_state=seed))
        m.fit(Z.loc[tr, sel], ylab[tr])
        p[te] = m.predict_proba(Z.loc[te, sel])[:, 1]
        info[st] = {'n_after_filter': len(cols), 'top10': sel[:10]}
    return p, info


# ---------- experiments ----------
def E0(seed=0, ylab=None):
    return rf_pipeline(raw_features(DF), 'z', 'raw', seed=seed, ylab=ylab)


def E2(norm_mode='z'):
    return rf_pipeline(canonicalise(raw_features(DF)), norm_mode, 'canon', use_avail=True)


EXPS = {
    'E0': ('E0_baseline_repro', 'RF(500) + nested top-50 RF-importance selection, site z-score, filters fit on training sites; raw channel columns.', E0),
    'E2': ('E2_common_support', 'Canonical channel names (site aliases merged) + drop features >10% missing at the target site (label-free, transductive).', E2),
    'E5': ('E5_harm_none', 'E2 pipeline with no site harmonisation (fully inductive).', lambda: E2('none')),
}


def score_and_save(key, p, info, seeds):
    name, desc, _ = EXPS[key]
    a = site_aucs(y, p, s); ci = boot_ci(y, p, s, IDX)
    res = {'auc': {k: round(v, 3) for k, v in a.items()}, 'ci95': ci, 'info': info}
    ref = os.path.join(RES, EXPS['E0'][0], 'predictions.csv')
    if key != 'E0' and os.path.exists(ref):
        p0 = pd.read_csv(ref)['pred'].values
        d, dci, p_le0 = paired_delta(y, p, p0, s, IDX)
        res['delta_vs_E0'] = {'obs': d, 'ci95': dci, 'boot_frac_delta_le_0': p_le0}
    save(name, desc, DF, p, res, seeds)
    print(json.dumps({k: res[k] for k in res if k != 'info'}, default=str), flush=True)
    return res


def E7():
    """Permutation null (labels shuffled within each training site) + seed spread for E0."""
    out = {'seed_runs': {}, 'perm_weighted': []}
    for sd in [1, 2]:
        p, _ = E0(seed=sd); out['seed_runs'][sd] = {k: round(v, 3) for k, v in site_aucs(y, p, s).items()}
        print('seed', sd, out['seed_runs'][sd], flush=True)
    rng = np.random.default_rng(777)
    for k in range(20):
        yp = y.copy()
        for st in SITES:
            m = np.where(s == st)[0]; yp[m] = rng.permutation(y[m])
        p, _ = E0(seed=0, ylab=yp)   # trained on permuted labels, scored on TRUE labels
        out['perm_weighted'].append(round(site_aucs(y, p, s)['weighted'], 3))
        print('perm', k, out['perm_weighted'][-1], flush=True)
    w = np.array(out['perm_weighted'])
    out['perm_summary'] = {'mean': round(w.mean(), 3), 'sd': round(w.std(), 3), 'p95': round(np.percentile(w, 95), 3), 'max': round(w.max(), 3)}
    d = os.path.join(RES, 'E7_null_and_seeds'); os.makedirs(d, exist_ok=True)
    open(os.path.join(d, 'description.txt'), 'w').write('E0 with labels permuted within training sites (20 perms, perm seed 777, model seed 0) and E0 with model seeds 1,2.\n')
    json.dump(dict(out, seeds={'model': [0, 1, 2], 'perm_rng': 777}), open(os.path.join(d, 'metrics.json'), 'w'), indent=2)
    print(out['perm_summary'], flush=True)


if __name__ == '__main__':
    for key in sys.argv[1:]:
        t = time.time()
        if key == 'E7':
            E7()
        else:
            p, info = EXPS[key][2]()
            score_and_save(key, p, info, {'model': 0, 'inner_cv': 0, 'bootstrap': BOOT_SEED})
        print(key, 'done in %.0fs' % (time.time() - t), flush=True)
