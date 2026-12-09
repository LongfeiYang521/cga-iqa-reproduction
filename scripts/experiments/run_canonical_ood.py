"""统一 harness 复核跨失真 OOD：复用 run_canonical_crossdomain 的训练协议。
LIVE 5 种失真 Leave-One-Distortion-Out，加 KADID 生成增强，对比 baseline/gen/real_count。
"""
import os, re, time, argparse, sys
import numpy as np
import pandas as pd
import torch
import scipy.io as sio
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_canonical_crossdomain import (train_head, zscore_fit, zscore_apply,
                                       standardize_y, metrics, set_seed, DEVICE)

ROOT = '/mnt/workspace/genaug'
REFNAMES = os.path.join(ROOT, 'datasets/live/refnames_all.mat')
DISTS = ['jpeg', 'jp2k', 'wn', 'gblur', 'fastfading']


def distort_type(path):
    parts = [x for x in str(path).replace('\\', '/').split('/') if x]
    for d in DISTS:
        if d in parts:
            return d
    return None


def load_live(path):
    d = dict(np.load(path, allow_pickle=True))
    feats = d['feats'].astype(np.float32)
    dmos = d['scores'].astype(np.float32)
    paths = [str(p) for p in d['paths']]
    types = np.array([distort_type(p) for p in paths])
    rn = sio.loadmat(REFNAMES)['refnames_all'].ravel()
    names = [re.sub(r'\.bmp$', '', str(np.asarray(x).ravel()[0]).strip("'[] ")) for x in rn]
    uniq = sorted(set(names)); rid = {n: i for i, n in enumerate(uniq)}
    refs = np.array([rid[n] for n in names])
    labels = (dmos.max() - dmos) / (dmos.max() - dmos.min() + 1e-8)
    return feats, labels, types, refs


def run_one(Xtr, ytr, Xva, yva, Xte, yte, Xaug, yaug, raug, seed, cond, w_aug):
    set_seed(seed)
    if cond == 'gen' and Xaug is not None:
        n = int(w_aug * len(Xtr))
        rng = np.random.RandomState(seed + 7000)
        sel = rng.choice(len(Xaug), size=min(n, len(Xaug)), replace=False)
        Xtr = np.concatenate([Xtr, Xaug[sel]], 0)
        ytr = np.concatenate([ytr, yaug[sel]], 0)
    elif cond == 'real_count':
        n = int(w_aug * len(Xtr))
        rng = np.random.RandomState(seed + 7000)
        sel = rng.choice(len(Xtr), size=min(n, len(Xtr)), replace=False)
        Xtr = np.concatenate([Xtr, Xtr[sel]], 0)
        ytr = np.concatenate([ytr, ytr[sel]], 0)
    mu, sd = zscore_fit(Xtr)
    Xtrn, Xvan, Xten = zscore_apply(Xtr, mu, sd), zscore_apply(Xva, mu, sd), zscore_apply(Xte, mu, sd)
    ytrs, ymu, ysd = standardize_y(ytr); yvas = (yva - ymu) / ysd
    model = train_head(Xtrn, ytrs, Xvan, yvas, seed, arch='original', batch=32)
    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(Xten, dtype=torch.float32, device=DEVICE)).cpu().numpy() * ysd + ymu
    return metrics(yte, pred)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--feat', default='feature_cache/live_feat_v4.npz')
    ap.add_argument('--aug', default='feature_cache/augpool_gen_v1.npz')
    ap.add_argument('--kfeat', default='feature_cache/kadid_feat_v4.npz')
    ap.add_argument('--out', default='exp_v4/tables/canonical_ood.csv')
    ap.add_argument('--seeds', type=int, default=10)
    ap.add_argument('--w-aug', type=float, default=0.3)
    ap.add_argument('--split-seeds', type=int, nargs='+', default=[101, 102, 103, 104, 105])
    ap.add_argument('--tag', default='vitb')
    args = ap.parse_args()

    X, y, types, refs = load_live(args.feat)
    k = dict(np.load(args.kfeat, allow_pickle=True))
    kmin, kmax = float(k['scores'].min()), float(k['scores'].max())
    a = dict(np.load(args.aug, allow_pickle=True))
    Xaug = a['feats'].astype(np.float32)
    yaug = np.clip((a['dmos'].astype(np.float32) - kmin) / (kmax - kmin + 1e-8), 0, 1)
    print('[%s] LIVE %d, aug %d' % (args.tag, len(X), len(Xaug)), flush=True)

    seeds = list(range(42, 42 + args.seeds))
    rows = []
    t0 = time.time()
    for ss in args.split_seeds:
        # 按参考图划分 val/tr（与 test 失真无关，只保证内容不重叠）
        rng = np.random.RandomState(ss)
        all_refs = np.sort(np.unique(refs))
        sh = rng.permutation(all_refs)
        va_refs = set(sh[:6].tolist()); tr_refs = set(sh[6:].tolist())
        for td in DISTS:
            te = types == td
            rest = ~te
            va = rest & np.isin(refs, list(va_refs))
            tr = rest & np.isin(refs, list(tr_refs))
            for seed in seeds:
                for cond in ['baseline', 'gen', 'real_count']:
                    m = run_one(X[tr], y[tr], X[va], y[va], X[te], y[te],
                                Xaug, yaug, None, seed, cond, args.w_aug)
                    rows.append(dict(split_seed=ss, test_dist=td, seed=seed, cond=cond, **m))
            print('[%s] split=%s test=%s done (%.0fs)' % (args.tag, ss, td, time.time()-t0), flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print('\nSUMMARY', args.out, flush=True)
    for td, g in df.groupby('test_dist'):
        b = g[g.cond == 'baseline'].srcc.values
        gen = g[g.cond == 'gen'].srcc.values
        print(td, 'base %.4f gen %.4f delta %+.4f p=%.4f' %
              (b.mean(), gen.mean(), gen.mean()-b.mean(), stats.ttest_rel(gen, b).pvalue), flush=True)
    b = df[df.cond == 'baseline'].srcc.values
    gen = df[df.cond == 'gen'].srcc.values
    print('OVERALL base %.4f gen %.4f delta %+.4f t=%.3f p=%.4f n=%d win %d/%d' %
          (b.mean(), gen.mean(), gen.mean()-b.mean(), stats.ttest_rel(gen, b).statistic,
           stats.ttest_rel(gen, b).pvalue, len(b), int((gen > b).sum()), len(b)), flush=True)


if __name__ == '__main__':
    main()
