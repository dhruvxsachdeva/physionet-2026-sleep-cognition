"""Collect <PHYSIONET_RESULTS>/<exp>/metrics.json into <PHYSIONET_RESULTS>/summary_table.csv (one row per experiment)."""
import sys, os, json, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loso_harness import RES, SITES, pd

import re

rows = []
_num = lambda f: (int(re.match(r'E(\d+)', os.path.basename(os.path.dirname(f))).group(1)), f)
for f in sorted(glob.glob(os.path.join(RES, 'E*', 'metrics.json')), key=_num):
    name = os.path.basename(os.path.dirname(f))
    m = json.load(open(f))
    desc = open(os.path.join(os.path.dirname(f), 'description.txt')).read().strip()
    if 'auc' not in m:  # E7 (null / seeds) has no single prediction vector
        ps = m['perm_summary']
        rows.append({'experiment': name, 'description': desc,
                     'weighted_auc': ps['mean'], 'note': f"permutation null: mean {ps['mean']} sd {ps['sd']} 95th pct {ps['p95']} max {ps['max']}; "
                     + '; '.join(f"seed {k}: weighted {v['weighted']}" for k, v in m['seed_runs'].items())})
        continue
    r = {'experiment': name, 'description': desc}
    for st in SITES:
        r[f'auc_{st}'] = m['auc'][st]; r[f'ci_{st}'] = '[%.3f, %.3f]' % tuple(m['ci95'][st])
    r['weighted_auc'] = m['auc']['weighted']; r['ci_weighted'] = '[%.3f, %.3f]' % tuple(m['ci95']['weighted'])
    if 'delta_vs_E0' in m:
        d = m['delta_vs_E0']
        r['delta_vs_E0'] = d['obs']; r['delta_ci95'] = '[%.3f, %.3f]' % tuple(d['ci95'])
        bf = m.get('delta_vs_E0_bonferroni')
        if bf: r['delta_ci_bonferroni'] = '[%.3f, %.3f]' % tuple(bf['ci'])
        r['beats_E0'] = ('confirmed (Bonferroni)' if bf and bf['ci'][0] > 0 else
                         'exploratory (95% only)' if d['ci95'][0] > 0 else 'no')
    r['seeds'] = json.dumps(m.get('seeds'))
    rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(os.path.join(RES, 'summary_table.csv'), index=False)
print(df.drop(columns=['description', 'seeds']).to_string())
