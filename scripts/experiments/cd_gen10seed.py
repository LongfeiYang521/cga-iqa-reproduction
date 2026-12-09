#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""跨域泛化验证：KADID 训练(含/不含生成增强) -> LIVE 全部 982 张测试。
用法:
  python -u run_cross_domain_aug.py --inspect     # 只查数据
  python -u run_cross_domain_aug.py --seeds 5     # 正式跑
"""
import os, sys, re, time, json, argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = "/mnt/workspace/genaug"
FEAT_DIR = os.path.join(ROOT, "feature_cache")
KADID_NPZ = os.path.join(FEAT_DIR, "kadid_feat_v4.npz")
AUG_NPZ   = os.path.join(FEAT_DIR, "augpool_gen_v1.npz")
LIVE_NPZ  = os.path.join(FEAT_DIR, "live_feat_v4.npz")
LIVE_CSV  = os.path.join(ROOT, "datasets/live/dmos.csv")
OUT_DIR   = os.path.join(ROOT, "exp_v4/tables")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS = [42, 123, 456, 789, 2024, 11, 22, 33, 44, 55]
W_AUG, LR, WD, BATCH, EPOCHS, PATIENCE = 0.3, 1e-3, 1e-4, 32, 200, 30
KADID_SEED, KADID_N_TEST, KADID_N_VAL = 42, 16, 8

sys.path.insert(0, ROOT)
from iqa_save import compute_all_metrics

def log(m): print("[{}] {}".format(time.strftime("%H:%M:%S"), m), flush=True)

class MLP(nn.Module):
    def __init__(self, in_dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 1))
    def forward(self, x): return self.net(x).squeeze(-1)

def load_kadid():
    d = np.load(KADID_NPZ, allow_pickle=True)
    return (d["feats"].astype(np.float32), d["scores"].astype(np.float32),
            [str(p) for p in d["paths"]], d["refs"].astype(np.int64))

def load_live():
    d = np.load(LIVE_NPZ, allow_pickle=True)
    feats = d["feats"].astype(np.float32)
    paths = [str(p) for p in d["paths"]]
    df = pd.read_csv(LIVE_CSV)
    lower = {str(c).lower(): c for c in df.columns}
    c_img, c_dmos = lower.get("dist_img"), lower.get("dmos")
    key2d = {}
    for _, row in df.iterrows():
        k = str(row[c_img]).replace("\\", "/").strip().lstrip("./")
        try: key2d[k] = float(row[c_dmos])
        except: pass
    y = np.full(len(paths), np.nan)
    for i, p in enumerate(paths):
        rel = str(p).replace("\\", "/")
        if "datasets/live/" in rel: rel = rel.split("datasets/live/", 1)[1]
        parts = [x for x in rel.split("/") if x]
        cands = (["{}/{}".format(parts[-2], parts[-1])] if len(parts) >= 2 else []) + (parts[-1:] if parts else [])
        for c in cands:
            if c in key2d: y[i] = key2d[c]; break
    if not np.all(np.isfinite(y)): raise ValueError("LIVE 标签存在 NaN")
    return feats, (-y).astype(np.float32)

def split_kadid(refs):
    uniq = np.unique(refs); rng = np.random.RandomState(KADID_SEED)
    perm = rng.permutation(len(uniq))
    te = set(uniq[perm[:KADID_N_TEST]].tolist())
    va = set(uniq[perm[KADID_N_TEST:KADID_N_TEST+KADID_N_VAL]].tolist())
    tr = set(uniq[perm[KADID_N_TEST+KADID_N_VAL:]].tolist())
    i_tr = np.where(np.isin(refs, list(tr)))[0]
    i_va = np.where(np.isin(refs, list(va)))[0]
    return i_tr, i_va, tr

def train_eval(Xtr, ytr, Xva, yva, Xte, yte, seed):
    torch.manual_seed(seed); np.random.seed(seed); torch.cuda.manual_seed_all(seed)
    mu, sd = float(ytr.mean()), float(ytr.std())
    tr_ds = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy((ytr-mu)/sd))
    va_ds = TensorDataset(torch.from_numpy(Xva), torch.from_numpy((yva-mu)/sd))
    tr_ld = DataLoader(tr_ds, batch_size=BATCH, shuffle=True, drop_last=True)
    va_ld = DataLoader(va_ds, batch_size=BATCH, shuffle=False)
    net = MLP(Xtr.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    crit = nn.MSELoss()
    def ev(X):
        net.eval(); outs = []
        with torch.no_grad():
            for i in range(0, len(X), BATCH):
                outs.append(net(torch.from_numpy(X[i:i+BATCH]).to(DEVICE)).cpu().numpy())
        return np.concatenate(outs)*sd+mu
    best, wait, bst, bep = -1, 0, None, 0
    yva_full = yva*np.array(1.0)+0.0  # 保持原始尺度用于 SRCC
    for ep in range(1, EPOCHS+1):
        net.train()
        for xb, yb in tr_ld:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad(); loss = crit(net(xb), yb); loss.backward(); opt.step()
        vp = ev(Xva); vs = compute_all_metrics(yva, vp)["SRCC"]
        if vs > best:
            best, wait, bep = vs, 0, ep
            bst = {k: v.cpu().clone() for k, v in net.state_dict().items()}
        else: wait += 1
        if wait >= PATIENCE: break
    net.load_state_dict(bst)
    return compute_all_metrics(yte, ev(Xte)), bep

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--inspect", action="store_true")
    args = ap.parse_args()
    seeds = SEEDS[:args.seeds]
    log("="*70); log("跨域泛化: KADID 训练 -> LIVE 测试 (增强 vs 无增强)"); log("="*70)
    Xk, yk, pk, refs_k = load_kadid()
    log("  KADID {} 张, {} refs, dim {}".format(len(yk), len(np.unique(refs_k)), Xk.shape[1]))
    i_tr, i_va, tr_refs = split_kadid(refs_k)
    log("  划分: train {} / val {} (seed={})".format(len(i_tr), len(i_va), KADID_SEED))
    if not os.path.exists(LIVE_NPZ):
        log("  [缺失] {} -> 请先运行 prepare_live.py 提 LIVE 特征".format(LIVE_NPZ)); return
    Xl, yl = load_live()
    log("  LIVE {} 张, dim {}".format(len(yl), Xl.shape[1]))
    if Xl.shape[1] != Xk.shape[1]:
        log("  [警告] 维度不一致 {} vs {}，无法跨域".format(Xl.shape[1], Xk.shape[1])); return
    ad = np.load(AUG_NPZ, allow_pickle=True)
    af = ad["feats"].astype(np.float32); ad_ = ad["dmos"].astype(np.float32); ar = ad["ref_img"].astype(np.int64)
    mask = np.isin(ar, list(tr_refs)); af_tr, ad_tr = af[mask], ad_[mask]
    log("  增强池 {} 张, 训练 refs 对应 {} 张".format(len(af), len(af_tr)))
    if args.inspect:
        log("--inspect 完成，未训练。"); return
    Xk_tr, yk_tr = Xk[i_tr], yk[i_tr]
    Xk_va, yk_va = Xk[i_va], yk[i_va]
    rows = []
    for s in seeds:
        rng = np.random.RandomState(s)
        t0 = time.time(); m_bl, bep = train_eval(Xk_tr, yk_tr, Xk_va, yk_va, Xl, yl, s)
        rows.append({"line": "baseline", "seed": s, "srcc": m_bl["SRCC"], "plcc": m_bl["PLCC"],
                     "krcc": m_bl["KRCC"], "rmse": m_bl["RMSE"], "best_ep": bep})
        log("  [baseline] s={} SRCC={:.4f} PLCC={:.4f} KRCC={:.4f} RMSE={:.4f} ({:.0f}s)".format(
            s, m_bl["SRCC"], m_bl["PLCC"], m_bl["KRCC"], m_bl["RMSE"], time.time()-t0))
        n_aug = int(W_AUG*len(Xk_tr))
        sel = rng.choice(len(af_tr), size=min(n_aug, len(af_tr)), replace=False)
        Xtr2 = np.concatenate([Xk_tr, af_tr[sel]], 0); ytr2 = np.concatenate([yk_tr, ad_tr[sel]], 0)
        p = rng.permutation(len(Xtr2)); Xtr2, ytr2 = Xtr2[p], ytr2[p]
        t0 = time.time(); m_gn, bep = train_eval(Xtr2, ytr2, Xk_va, yk_va, Xl, yl, s)
        rows.append({"line": "gen_w03", "seed": s, "srcc": m_gn["SRCC"], "plcc": m_gn["PLCC"],
                     "krcc": m_gn["KRCC"], "rmse": m_gn["RMSE"], "best_ep": bep})
        log("  [gen_w03 ] s={} SRCC={:.4f} PLCC={:.4f} KRCC={:.4f} RMSE={:.4f} ({:.0f}s)".format(
            s, m_gn["SRCC"], m_gn["PLCC"], m_gn["KRCC"], m_gn["RMSE"], time.time()-t0))
    df = pd.DataFrame(rows); os.makedirs(OUT_DIR, exist_ok=True)
    fp = os.path.join(OUT_DIR, "cd_gen10seed.csv"); df.to_csv(fp, index=False)
    from scipy import stats
    log("="*70); log("跨域泛化汇总 (KADID -> LIVE, 全部 982 张测试)")
    bl = df[df.line == "baseline"]; gn = df[df.line == "gen_w03"]
    for k in ["srcc", "plcc", "krcc", "rmse"]:
        log("  {:5s} baseline={:.4f}±{:.4f}  gen_w03={:.4f}±{:.4f}  d={:+.4f}".format(
            k.upper(), bl[k].mean(), bl[k].std(ddof=1), gn[k].mean(), gn[k].std(ddof=1), gn[k].mean()-bl[k].mean()))
    t, pv = stats.ttest_rel(gn["srcc"].values, bl["srcc"].values)
    log("  配对 t 检验(SRCC): t={:.3f}, p={:.4f} ({})".format(t, pv, "显著" if pv < 0.05 else "不显著"))
    log("结果 -> {}".format(fp))
    log("完成。")

if __name__ == "__main__":
    main()
