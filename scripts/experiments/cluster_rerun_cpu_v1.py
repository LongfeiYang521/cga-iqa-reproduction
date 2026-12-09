#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 主设定 cluster-robust 重跑 v1（CPU 可跑，用现成特征缓存，零新提特征）
# 10 个按参考图划分的 split × 5 seeds，每 split 训练 baseline/gen_w03，落盘 split 标记
# 直接算 cluster t + wild cluster bootstrap，回应 R1-M2/R2-M1
# 用法：python -u cluster_rerun_cpu_v1.py --inspect   /   python -u cluster_rerun_cpu_v1.py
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

DEVICE = torch.device("cpu")  # CPU 版：0.13M MLP，特征已缓存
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

def split_kadid(refs, split_seed=KADID_SEED):
    uniq = np.unique(refs); rng = np.random.RandomState(split_seed)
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


def main2():
    import argparse, sys
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--splits", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=200)
    args = ap.parse_args()
    log("="*70)
    log("cluster 重跑: CPU + 缓存特征 | {} splits x {} seeds | epochs={}".format(args.splits,args.seeds,args.epochs))
    log("="*70)
    Xk, yk, pk, refs_k = load_kadid()
    Xl, yl = load_live()
    ad = np.load(AUG_NPZ, allow_pickle=True)
    af = ad["feats"].astype(np.float32); ad_ = ad["dmos"].astype(np.float32); ar = ad["ref_img"].astype(np.int64)
    log("KADID {} | LIVE {} | aug pool {}".format(len(yk),len(yl),len(af)))
    if args.inspect:
        log("[INSPECT] 特征缓存齐全，CPU 可跑。预计 {}x{}x2 = {} 次训练".format(args.splits,args.seeds,args.splits*args.seeds*2))
        return
    import csv
    from collections import defaultdict
    import random, math
    rows=[]
    uniq = np.unique(refs_k)
    for si in range(args.splits):
        ss = 1000+si
        i_tr,i_va,tr_refs = split_kadid(refs_k, split_seed=ss)
        mask = np.isin(ar, list(tr_refs)); af_tr, ad_tr = af[mask], ad_[mask]
        log("[split {}] train {} val {} aug {}".format(si,len(i_tr),len(i_va),len(af_tr)))
        Xk_tr,yk_tr = Xk[i_tr],yk[i_tr]; Xk_va,yk_va = Xk[i_va],yk[i_va]
        for s in range(args.seeds):
            seed = SEEDS[s % len(SEEDS)]
            rng = np.random.RandomState(seed+si)
            t0=time.time()
            mb,_ = train_eval(Xk_tr,yk_tr,Xk_va,yk_va,Xl,yl,seed)
            rows.append({"split":str(si),"seed":str(seed),"line":"baseline","srcc":mb["SRCC"]})
            n_aug=int(W_AUG*len(Xk_tr)); sel=rng.choice(len(af_tr),size=min(n_aug,len(af_tr)),replace=False)
            X2=np.concatenate([Xk_tr,af_tr[sel]],0); y2=np.concatenate([yk_tr,ad_tr[sel]],0)
            p=rng.permutation(len(X2)); X2,y2=X2[p],y2[p]
            mg,_ = train_eval(X2,y2,Xk_va,yk_va,Xl,yl,seed)
            rows.append({"split":str(si),"seed":str(seed),"line":"gen_w03","srcc":mg["SRCC"]})
            log("  s{} seed{} base {:.4f} gen {:.4f} delta {:+.4f} ({:.0f}s)".format(si,seed,mb["SRCC"],mg["SRCC"],mg["SRCC"]-mb["SRCC"],time.time()-t0))
    out_csv=os.path.join(OUT_DIR,"p1_cluster_rerun_runs.csv")
    with open(out_csv,"w",newline="",encoding="utf-8") as fh:
        w=csv.DictWriter(fh,fieldnames=["split","seed","line","srcc"]); w.writeheader(); w.writerows(rows)
    log("saved runs: "+out_csv)
    # cluster 检验
    g=defaultdict(dict)
    for r in rows: g[(r["split"],r["seed"])][r["line"]]=float(r["srcc"])
    d=[(v["gen_w03"]-v["baseline"], k[0]) for k,v in g.items() if "gen_w03" in v and "baseline" in v]
    cm=defaultdict(list)
    for val,c in d: cm[c].append(val)
    ks=sorted(cm); K=len(ks)
    means=[sum(cm[c])/len(cm[c]) for c in ks]; mbar=sum(means)/K
    vb=sum((m-mbar)**2 for m in means)/(K-1) if K>1 else 0
    se=math.sqrt(vb/K) if vb>0 else 0; t=mbar/se if se else 0
    random.seed(42); cnt=0; Bn=5000
    for _ in range(Bn):
        w={c:random.choice([-1,1]) for c in ks}
        bm=[sum(v*w[c] for v in cm[c])/len(cm[c]) for c in ks]
        if abs(sum(bm)/K)>=abs(mbar): cnt+=1
    p=(cnt+1)/(Bn+1)
    log("="*70)
    log("n_runs {} | clusters {} | mean delta {:.6f} | SE {:.6f} | t {:.4f} | df {} | p_wcb {:.6f}".format(len(d),K,mbar,se,t,K-1,p))
    log("[JUDGE] "+("CLUSTER-ROBUST POSITIVE" if t>0 and p<0.05 else "CLUSTER NOT SIGNIFICANT"))
    res={"n_runs":len(d),"n_clusters":K,"mean_delta":round(mbar,6),"se":round(se,6),"t":round(t,4),"df":K-1,"p_wcb":round(p,6),
         "verdict":"POSITIVE" if t>0 and p<0.05 else "NOT_SIG"}
    jf=os.path.join(OUT_DIR,"p1_cluster_rerun_result.json")
    json.dump(res,open(jf,"w"),indent=2); log("saved: "+jf)

if __name__=="__main__":
    main2()
