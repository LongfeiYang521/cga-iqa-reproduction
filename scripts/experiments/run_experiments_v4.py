"""跨失真类型域泛化（Leave-One-Distortion-Out）+ 生成式增强验证。

用 LIVE 的 5 种失真作为 5 个域：4 种训练、1 种测试。
对比 baseline vs KADID 生成增强（跨数据集增强源）。
数据加载复用修复版的正确逻辑（29 refs, DMOS→MOS 方向）。
"""
import os, re, time, argparse
import numpy as np
import pandas as pd
from gaiqa_core import train_mlp, predict, all_metrics, log

ROOT = os.path.dirname(os.path.abspath(__file__))
LIVE_PATH = os.path.join(ROOT, 'feature_cache/live_feat_v4.npz')
REFNAMES = os.path.join(ROOT, 'datasets/live/refnames_all.mat')
AUG_POOL = os.path.join(ROOT, 'feature_cache/augpool_gen_v1.npz')
KADID_PATH = os.path.join(ROOT, 'feature_cache/kadid_feat_v4.npz')
TABLE_DIR = os.path.join(ROOT, 'exp_v4/tables')
os.makedirs(TABLE_DIR, exist_ok=True)
DISTS = ['jpeg', 'jp2k', 'wn', 'gblur', 'fastfading']


def distort_type(path):
    p = str(path).replace('\\', '/')
    parts = [x for x in p.split('/') if x]
    # 失真类型是倒数第二级目录
    for d in DISTS:
        if d in parts:
            return d
    return None


def load_all():
    d = dict(np.load(LIVE_PATH, allow_pickle=True))
    feats = d['feats'].astype(np.float32)
    dmos = d['scores'].astype(np.float32)
    paths = [str(p) for p in d['paths']]
    types = np.array([distort_type(p) for p in paths])
    # DMOS → 越大越好，归一化
    labels = (dmos.max() - dmos) / (dmos.max() - dmos.min() + 1e-8)
    # 参考图 ID（用于按 ref 划分 train/val，避免内容泄漏）
    import scipy.io as sio
    rn = sio.loadmat(REFNAMES)['refnames_all'].ravel()
    refs = []
    for x in rn:
        arr = np.asarray(x).ravel()
        refs.append(re.sub(r'\.bmp$', '', str(arr[0]).strip("'[] ") if len(arr) else 'x'))
    uniq = sorted(set(refs)); rid = {n: i for i, n in enumerate(uniq)}
    refs = np.array([rid[n] for n in refs])
    log(f'LIVE: {len(feats)}张, 5失真类型 {dict(zip(*np.unique(types, return_counts=True)))}')
    return feats, labels, types, refs


def load_aug(kmin, kmax):
    """KADID 生成增强池（跨数据集增强源）。"""
    d = dict(np.load(AUG_POOL, allow_pickle=True))
    af = d['feats'].astype(np.float32)
    al = d['dmos'].astype(np.float32)
    al = np.clip((al - kmin) / (kmax - kmin + 1e-8), 0, 1)
    log(f'KADID 生成增强池: {len(af)}张')
    return af, al


def run_one(Xtr, ytr, Xva, yva, Xte, yte, seeds, name, Xaug=None, yaug=None):
    rows = []
    for s in seeds:
        t0 = time.time()
        if Xaug is not None:
            rng = np.random.default_rng(s)
            sel = rng.choice(len(Xaug), size=len(Xaug), replace=False)
            Xt = np.concatenate([Xtr, Xaug[sel]], 0)
            yt = np.concatenate([ytr, yaug[sel]], 0)
            p = rng.permutation(len(Xt))
            Xt, yt = Xt[p], yt[p]
        else:
            Xt, yt = Xtr, ytr
        model, mu, sd = train_mlp(Xt, yt, Xva, yva, seed=s)
        pred = predict(model, Xte, mu, sd)
        m = all_metrics(yte, pred)
        rows.append(dict(exp=name, seed=s, test_dist=name.split('_')[-1],
                         srcc=m['SRCC'], plcc=m['PLCC'], krcc=m['KRCC'], rmse=m['RMSE']))
        log(f'  [{name}] seed={s} SRCC={m["SRCC"]:.4f} PLCC={m["PLCC"]:.4f} ({time.time()-t0:.1f}s)')
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--inspect', action='store_true')
    args = ap.parse_args()
    seeds = list(range(args.seeds))

    X, y, types, refs = load_all()
    if args.inspect:
        return

    k = dict(np.load(KADID_PATH, allow_pickle=True))
    sk = k['scores'].astype(np.float32)
    Xaug, yaug = load_aug(float(sk.min()), float(sk.max()))

    rng = np.random.default_rng(42)
    all_refs = np.sort(np.unique(refs))
    sh = rng.permutation(all_refs)
    # 用参考图划分 train/val，保证 val 与 test 内容不重叠
    va_refs = set(sh[:6].tolist())
    tr_refs = set(sh[6:].tolist())

    all_rows = []
    for td in DISTS:
        log(f'\n=== Leave-One-Distortion-Out: test={td} ===')
        te = types == td
        rest = ~te
        # 训练集/验证集：非测试失真 + 按 ref 划分
        va = rest & np.isin(refs, list(va_refs))
        tr = rest & np.isin(refs, list(tr_refs))
        log(f'  train={tr.sum()} val={va.sum()} test={te.sum()}')
        all_rows += run_one(X[tr], y[tr], X[va], y[va], X[te], y[te], seeds, f'base_{td}')
        all_rows += run_one(X[tr], y[tr], X[va], y[va], X[te], y[te], seeds,
                            f'gen_{td}', Xaug, yaug)

    df = pd.DataFrame(all_rows)
    fp = os.path.join(TABLE_DIR, 'distortion_generalization.csv')
    df.to_csv(fp, index=False, float_format='%.6f')

    log('\n' + '=' * 66)
    log('跨失真类型泛化汇总（5 种失真 × 5 seeds）')
    log('=' * 66)
    piv = df.groupby('exp').srcc.agg(['mean', 'std'])
    base = df[df.exp.str.startswith('base')].groupby('test_dist').srcc.mean()
    gen = df[df.exp.str.startswith('gen')].groupby('test_dist').srcc.mean()
    for td in DISTS:
        log(f'  {td:12s}: base={base[td]:.4f} gen={gen[td]:.4f} delta={gen[td]-base[td]:+.4f}')
    log(f'  MEAN         : base={base.mean():.4f} gen={gen.mean():.4f} delta={gen.mean()-base.mean():+.4f}')


if __name__ == '__main__':
    main()
