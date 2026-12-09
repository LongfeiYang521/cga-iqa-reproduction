import os, sys, time, random, argparse, re
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import scipy.io as sio
from scipy import stats
from scipy.optimize import curve_fit

ROOT = '/mnt/workspace/genaug'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
EARLY_STOP = 'source'
ARCH = 'original'


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def split_by_ref(refs, seed, ratios=(0.7, 0.1, 0.2)):
    refs = np.asarray(refs, dtype=object)
    uniq = sorted(set(refs.tolist()))
    rng = np.random.RandomState(seed); rng.shuffle(uniq)
    n = len(uniq); ntr = int(round(n*ratios[0])); nva = int(round(n*ratios[1]))
    trset = set(uniq[:ntr]); vaset = set(uniq[ntr:ntr+nva]); teset = set(uniq[ntr+nva:])
    idx = np.arange(len(refs))
    tr = idx[[r in trset for r in refs]]
    va = idx[[r in vaset for r in refs]]
    te = idx[[r in teset for r in refs]]
    return tr, va, te


def stratified_sample(indices, refs_arr, n_target, seed):
    idx = np.asarray(indices)
    if n_target >= len(idx): return idx
    rng = np.random.RandomState(seed)
    refs_arr = np.asarray(refs_arr, dtype=object)
    refs_for = refs_arr if refs_arr.shape[0] == idx.shape[0] else refs_arr[idx]
    groups = {}
    for i, r in zip(idx.tolist(), refs_for.tolist()):
        groups.setdefault(r, []).append(i)
    keys = sorted(groups.keys()); rng.shuffle(keys)
    out = []
    while len(out) < n_target:
        added = False
        for k in keys:
            if groups[k]:
                out.append(groups[k].pop(0)); added = True
                if len(out) >= n_target: break
        if not added: break
    return np.asarray(out, dtype=int)


def zscore_fit(x):
    return np.asarray(x.mean(0), np.float32), np.asarray(np.maximum(x.std(0), 1e-6), np.float32)

def zscore_apply(x, mu, sd):
    return (np.asarray(x, np.float32) - mu) / sd

def standardize_y(y):
    y = np.asarray(y, np.float32); m = float(y.mean()); s = float(max(y.std(), 1e-6))
    return (y-m)/s, m, s


class MLPHead(nn.Module):
    def __init__(self, d, hidden=128, dropout=0.1, arch='original'):
        super().__init__()
        if arch == 'original':
            self.net = nn.Sequential(
                nn.Linear(d, 256), nn.ReLU(), nn.Dropout(0.3),
                nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.2),
                nn.Linear(128, 1))
        else:
            self.net = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(inplace=True),
                                     nn.Dropout(dropout), nn.Linear(hidden, 1))
    def forward(self, x): return self.net(x).squeeze(-1)


def _logistic5(x, b1, b2, b3, b4, b5):
    return b1 + (b2-b1)/(1.0+np.exp(-(x-b3)/np.abs(b4)+b5))


def metrics(y, p):
    y = np.asarray(y, np.float64); p = np.asarray(p, np.float64)
    m = np.isfinite(y) & np.isfinite(p); y = y[m]; p = p[m]
    if len(y) < 5: return dict(srcc=np.nan, plcc=np.nan, krcc=np.nan, rmse=np.nan)
    srcc = float(stats.spearmanr(y, p)[0]); krcc = float(stats.kendalltau(y, p)[0])
    pm, ps = float(p.mean()), float(max(p.std(), 1e-6)); ymin, ymax = float(y.min()), float(y.max())
    pn = (p-pm)/ps; yn = (y-ymin)/max(ymax-ymin, 1e-6)
    plcc = np.nan
    try:
        popt, _ = curve_fit(_logistic5, pn, yn, p0=[0,1,0,1,0], maxfev=20000)
        plcc = float(stats.pearsonr(yn, _logistic5(pn, *popt))[0])
    except Exception:
        plcc = float(stats.pearsonr(yn, pn)[0])
    rmse = float(np.sqrt(np.mean((y-p)**2)))
    return dict(srcc=srcc, plcc=plcc, krcc=krcc, rmse=rmse)


def train_head(Xtr, ytr, Xva, yva, seed, epochs=200, patience=30, lr=1e-3, wd=1e-4, hidden=128, arch='original', batch=32):
    set_seed(seed)
    model = MLPHead(Xtr.shape[1], hidden, arch=arch).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.MSELoss()
    xt = torch.tensor(Xtr, dtype=torch.float32, device=DEVICE)
    yt = torch.tensor(ytr, dtype=torch.float32, device=DEVICE)
    xv = torch.tensor(Xva, dtype=torch.float32, device=DEVICE)
    yv_np = np.asarray(yva, np.float64)
    best = -2.0; best_state = None; wait = 0
    for ep in range(1, epochs+1):
        model.train(); perm = torch.randperm(len(xt), device=DEVICE)
        for i in range(0, len(xt), batch):
            sel = perm[i:i+batch]
            loss = loss_fn(model(xt[sel]), yt[sel])
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        model.eval()
        with torch.no_grad(): pv = model(xv).cpu().numpy()
        vs = float(stats.spearmanr(yv_np, pv)[0]) if np.isfinite(pv).all() else -1.0
        if vs > best + 1e-6:
            best = vs; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}; wait = 0
        else:
            wait += 1
            if wait >= patience: break
    if best_state is not None: model.load_state_dict(best_state)
    return model


def load_np(path):
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}


def as_int_str(x):
    s = str(x).strip()
    try:
        return str(int(float(s)))
    except Exception:
        return s


def fix_live_target(tgt):
    """LIVE 缓存的 refs 全相同且 DMOS 方向相反，用 refnames_all.mat 修正。"""
    refmat = os.path.join(ROOT, 'datasets/live/refnames_all.mat')
    if not os.path.exists(refmat):
        return tgt
    rn = sio.loadmat(refmat)['refnames_all'].ravel()
    names = []
    for x in rn:
        arr = np.asarray(x).ravel()
        s = str(arr[0]) if len(arr) else ''
        s = re.sub(r'\.bmp$', '', s.strip("'[] "), flags=re.I)
        names.append(s)
    if len(names) != len(tgt['feats']):
        return tgt
    uniq = sorted(set(names)); rid = {n: i for i, n in enumerate(uniq)}
    tgt = dict(tgt)
    tgt['refs'] = np.array([rid[n] for n in names], dtype=np.int64)
    dmos = np.asarray(tgt['scores'], dtype=np.float32)
    tgt['scores'] = (dmos.max()-dmos)/(dmos.max()-dmos.min()+1e-8)
    print('[fix] LIVE refs=%d labels reversed' % len(uniq), flush=True)
    return tgt


def run_one(src, tgt, aug, split_seed, seed, w_aug, cond):
    Xs, ys, rs = src['feats'], src['scores'], src['refs']
    Xt, yt, rt = tgt['feats'], tgt['scores'], tgt['refs']
    kmin, kmax = float(ys.min()), float(ys.max())
    ys = (ys-kmin)/(kmax-kmin+1e-8)
    str_, sva_, ste_ = split_by_ref(rs, split_seed)
    _, tva_, tte_ = split_by_ref(rt, split_seed)
    Xtr, ytr = Xs[str_], ys[str_]
    Xte, yte = Xt[tte_], yt[tte_]
    if EARLY_STOP == 'source':
        Xva, yva = Xs[sva_], ys[sva_]
    else:
        Xva, yva = Xt[tva_], yt[tva_]
    if cond == 'gen':
        af = aug['feats']; al = np.asarray(aug['dmos'], np.float32); ar = np.asarray(aug['refs'], dtype=object)
        al = np.clip((al-kmin)/(kmax-kmin+1e-8), 0, 1)
        trs = set(as_int_str(r) for r in rs[str_])
        keep = np.array([as_int_str(r) in trs for r in ar])
        af, al, ar = af[keep], al[keep], ar[keep]
        n_aug = min(int(w_aug * len(Xtr)), len(af))
        sel = stratified_sample(np.arange(len(af)), ar, n_aug, seed+7000)
        Xtr = np.concatenate([Xtr, af[sel]], 0); ytr = np.concatenate([ytr, al[sel]], 0)
    elif cond == 'real_count':
        af = Xs[str_]; al = ys[str_]; ar = rs[str_]
        n_aug = int(w_aug * len(Xtr))
        sel = stratified_sample(np.arange(len(af)), ar, n_aug, seed+7000)
        Xtr = np.concatenate([Xtr, af[sel]], 0); ytr = np.concatenate([ytr, al[sel]], 0)
    mu, sd = zscore_fit(Xtr); Xtrn = zscore_apply(Xtr, mu, sd); Xvan = zscore_apply(Xva, mu, sd); Xten = zscore_apply(Xte, mu, sd)
    ytrs, ymu, ysd = standardize_y(ytr); yvas = (yva-ymu)/ysd
    model = train_head(Xtrn, ytrs, Xvan, yvas, seed, arch=ARCH, batch=32)
    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(Xten, dtype=torch.float32, device=DEVICE)).cpu().numpy()*ysd+ymu
    return metrics(yte, pred)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True); ap.add_argument('--tgt', required=True); ap.add_argument('--aug', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--seeds', type=int, default=10)
    ap.add_argument('--split-seeds', type=int, nargs='+', default=[101,102,103,104,105])
    ap.add_argument('--w-aug', type=float, default=0.3)
    ap.add_argument('--conds', nargs='+', default=['baseline','gen'])
    ap.add_argument('--fix-live', action='store_true')
    ap.add_argument('--early-stop', default='source', choices=['source','target'])
    ap.add_argument('--arch', default='original', choices=['original','simple'])
    args = ap.parse_args()
    global EARLY_STOP, ARCH
    EARLY_STOP, ARCH = args.early_stop, args.arch
    src, tgt, aug = load_np(args.src), load_np(args.tgt), load_np(args.aug)
    if args.fix_live:
        tgt = fix_live_target(tgt)
    seeds = list(range(42, 42+args.seeds))
    rows = []
    t0 = time.time()
    for ss in args.split_seeds:
        for seed in seeds:
            for cond in args.conds:
                m = run_one(src, tgt, aug, ss, seed, args.w_aug, cond)
                rows.append(dict(split_seed=ss, seed=seed, cond=cond, **m))
                print('[%s] split=%s seed=%s SRCC=%.4f PLCC=%.4f (%.1fs)' %
                      (cond, ss, seed, m['srcc'], m['plcc'], time.time()-t0), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print('\nSUMMARY', args.out, flush=True)
    for cond, g in df.groupby('cond'):
        print(cond, 'SRCC %.4f +/- %.4f' % (g.srcc.mean(), g.srcc.std()),
              'PLCC %.4f' % g.plcc.mean(), 'KRCC %.4f' % g.krcc.mean(), 'RMSE %.3f' % g.rmse.mean(), flush=True)
    if 'baseline' in args.conds and 'gen' in args.conds:
        b = df[df.cond=='baseline'].sort_values(['split_seed','seed']).srcc.values
        g = df[df.cond=='gen'].sort_values(['split_seed','seed']).srcc.values
        print('DELTA', g.mean()-b.mean(), 'paired t/p', stats.ttest_rel(g,b), 'win', int((g>b).sum()), '/', len(b), flush=True)


if __name__ == '__main__':
    main()
