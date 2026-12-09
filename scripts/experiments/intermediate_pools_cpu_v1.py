#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 中间对照池实验 v1（CPU，零新提特征）
# 从现有生成池构造 random-label / shuffled-feat 对照，解决 A-M2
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
REAL_NPZ  = os.path.join(FEAT_DIR, "augpool_real_v1.npz")
LIVE_CSV  = os.path.join(ROOT, "datasets/live/dmos.csv")
OUT_DIR   = os.path.join(ROOT, "exp_v4/tables")

DEVICE = torch.device("cpu")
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


def build_control_pools(af, ad_, ar, rng_seed=42):
    """从现有生成池构造三个中间对照池（不生成新图像、不提新特征）。
    generated       : 原始生成池 feats + 伪标签
    random_label    : 生成池 feats + 随机置换伪标签（检验标签信息是否必要）
    shuffled_feat   : 生成池 feats 按 ref 组内打乱 + 原标签（检验特征-标签配对）
    real_pool       : 真实程序化失真池（已有对照）
    """
    rng = np.random.RandomState(rng_seed)
    pools = {}
    pools["generated"] = (af.copy(), ad_.copy(), ar.copy())
    # random-label：保持特征，置换标签
    pools["random_label"] = (af.copy(), rng.permutation(ad_).copy(), ar.copy())
    # shuffled-feat：同一 ref 组内特征打乱，标签不变（破坏 feat-label 对应）
    afs = af.copy()
    for r in np.unique(ar):
        idx = np.where(ar == r)[0]
        afs[idx] = afs[rng.permutation(idx)]
    pools["shuffled_feat"] = (afs, ad_.copy(), ar.copy())
    # real pool（若存在）
    if os.path.exists(REAL_NPZ):
        rd = np.load(REAL_NPZ, allow_pickle=True)
        rf = rd["feats"].astype(np.float32)
        rl = rd.get("dmos", rd.get("scores", None))
        rr = rd.get("ref_img", None)
        if rl is not None and rr is not None:
            pools["real_pool"] = (rf, rl.astype(np.float32), rr.astype(np.int64))
    return pools


def main2():
    import argparse, csv
    ap=argparse.ArgumentParser()
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--seeds", type=int, default=5)
    args=ap.parse_args()
    log("="*70)
    log("中间对照池实验: generated vs random_label vs shuffled_feat vs real_pool")
    log("="*70)
    Xk,yk,pk,refs_k=load_kadid()
    Xl,yl=load_live()
    ad=np.load(AUG_NPZ,allow_pickle=True)
    af=ad["feats"].astype(np.float32); ad_=ad["dmos"].astype(np.float32); ar=ad["ref_img"].astype(np.int64)
    log("KADID {} | LIVE {} | gen pool {}".format(len(yk),len(yl),len(af)))
    pools=build_control_pools(af,ad_,ar)
    for name,(pf,pl,pr) in pools.items():
        log("  pool {}: n={} dim={} label mean={:.3f} std={:.3f}".format(name,len(pl),pf.shape[1],float(np.mean(pl)),float(np.std(pl))))
    if args.inspect:
        log("[INSPECT] 特征缓存齐全，CPU 可跑。"); return
    i_tr,i_va,tr_refs=split_kadid(refs_k)
    Xk_tr,yk_tr=Xk[i_tr],yk[i_tr]; Xk_va,yk_va=Xk[i_va],yk[i_va]
    log("train {} val {} (fixed split seed={})".format(len(i_tr),len(i_va),KADID_SEED))
    rows=[]
    seeds=SEEDS[:args.seeds]
    for name,(pf,pl,pr) in pools.items():
        mask=np.isin(pr,list(tr_refs)); pf_tr,pl_tr=pf[mask],pl[mask]
        log("[pool {}] train-ref samples {}".format(name,len(pl_tr)))
        for s in seeds:
            rng=np.random.RandomState(s)
            t0=time.time()
            mb,_=train_eval(Xk_tr,yk_tr,Xk_va,yk_va,Xl,yl,s)
            n_aug=int(W_AUG*len(Xk_tr)); sel=rng.choice(len(pf_tr),size=min(n_aug,len(pf_tr)),replace=False)
            X2=np.concatenate([Xk_tr,pf_tr[sel]],0); y2=np.concatenate([yk_tr,pl_tr[sel]],0)
            p=rng.permutation(len(X2)); X2,y2=X2[p],y2[p]
            mg,_=train_eval(X2,y2,Xk_va,yk_va,Xl,yl,s)
            rows.append({"pool":name,"seed":str(s),"baseline":mb["SRCC"],"augmented":mg["SRCC"],"delta":mg["SRCC"]-mb["SRCC"]})
            log("  {} s{} base {:.4f} aug {:.4f} delta {:+.4f} ({:.0f}s)".format(name,s,mb["SRCC"],mg["SRCC"],mg["SRCC"]-mb["SRCC"],time.time()-t0))
    out=os.path.join(OUT_DIR,"p1_intermediate_pools.csv")
    with open(out,"w",newline="",encoding="utf-8") as fh:
        w=csv.DictWriter(fh,fieldnames=["pool","seed","baseline","augmented","delta"]); w.writeheader(); w.writerows(rows)
    log("saved: "+out)
    log("="*70)
    pools_order=["generated","random_label","shuffled_feat","real_pool"]
    for name in pools_order:
        ds=[r["delta"] for r in rows if r["pool"]==name]
        if ds: log("  {:<15} mean delta {:+.4f} (n={})".format(name,sum(ds)/len(ds),len(ds)))
    log("="*70)
    log("[JUDGE] generated > random_label => 伪标签携带质量信息")
    log("[JUDGE] generated > shuffled_feat => 特征-标签配对携带质量信息")
    log("[JUDGE] generated > real_pool  => 生成扰动优于程序化真实退化")

if __name__=="__main__":
    main2()
