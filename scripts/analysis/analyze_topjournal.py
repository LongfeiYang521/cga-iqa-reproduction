"""Hierarchical paired analysis for the top-journal evidence matrix."""
import os
import glob
import argparse
import numpy as np
import pandas as pd
from scipy import stats


def holm(pvals):
    p = np.asarray(pvals, float)
    n = len(p)
    order = np.argsort(p)
    out = np.empty(n, float)
    running = 0.0
    for i, idx in enumerate(order):
        val = (n - i) * p[idx]
        running = max(running, val)
        out[idx] = min(1.0, running)
    return out


def cluster_bootstrap(deltas, split_seeds, n_boot=5000, seed=20261128):
    rng = np.random.RandomState(seed)
    uniq = np.unique(split_seeds)
    means = []
    for _ in range(n_boot):
        picks = rng.choice(uniq, size=len(uniq), replace=True)
        vals = np.concatenate([deltas[split_seeds == s] for s in picks])
        means.append(vals.mean())
    means = np.asarray(means)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize_one(path, metric='srcc', n_boot=5000):
    df = pd.read_csv(path)
    if metric not in df.columns:
        raise RuntimeError('%s missing %s' % (path, metric))
    base = df[df.cond == 'baseline'].sort_values(['split_seed', 'seed'])
    key = base[['split_seed', 'seed']].reset_index(drop=True)
    b = base[metric].values
    rows = []
    pvals = []
    for cond, g in df.groupby('cond'):
        if cond == 'baseline':
            continue
        g = g.sort_values(['split_seed', 'seed']).reset_index(drop=True)
        if not g[['split_seed', 'seed']].equals(key):
            g = g.merge(key, on=['split_seed', 'seed'], how='inner')
            b2 = df[(df.cond == 'baseline') & (df.split_seed.isin(g.split_seed)) &
                    (df.seed.isin(g.seed))].sort_values(['split_seed', 'seed'])[metric].values
        else:
            b2 = b
        d = g[metric].values - b2
        if len(d) < 2:
            continue
        lo, hi = cluster_bootstrap(d, g.split_seed.values, n_boot=n_boot)
        t = stats.ttest_rel(g[metric].values, b2)
        try:
            w = stats.wilcoxon(g[metric].values, b2)
            wp = float(w.pvalue)
        except Exception:
            wp = np.nan
        rows.append(dict(file=os.path.basename(path), cond=cond, n=len(d),
                         delta=float(d.mean()), ci_lo=lo, ci_hi=hi,
                         t=float(t.statistic), p=float(t.pvalue), p_wilcoxon=wp,
                         win=int((d > 0).sum()),
                         cohen_d=float(d.mean() / max(d.std(ddof=1), 1e-8))))
        pvals.append(float(t.pvalue))
    out = pd.DataFrame(rows)
    if len(out):
        out['p_holm'] = holm(pvals)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pattern', default='exp_v4/tables/topjournal/*.csv')
    ap.add_argument('--out', default='exp_v4/tables/topjournal/analysis_summary.csv')
    ap.add_argument('--metric', default='srcc')
    ap.add_argument('--boot', type=int, default=5000)
    args = ap.parse_args()
    paths = sorted(glob.glob(args.pattern))
    if not paths:
        raise RuntimeError('No CSV matched %s' % args.pattern)
    frames = [summarize_one(p, args.metric, args.boot) for p in paths]
    df = pd.concat(frames, ignore_index=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)
    pd.set_option('display.max_rows', 200)
    pd.set_option('display.width', 200)
    print(df[['file', 'cond', 'n', 'delta', 'ci_lo', 'ci_hi', 'p', 'p_holm', 'win']].to_string(index=False))
    print('\nsaved', args.out)


if __name__ == '__main__':
    main()
