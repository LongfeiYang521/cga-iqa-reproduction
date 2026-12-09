#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Export figure data for paper 1:
#   fig3_coordinates.csv : pool,dim1,dim2,quality_bin  (PCA on feature_cache)
#   fig1_ea25_falsify.csv: split_seed,delta_srcc,cum_mean  (EA25 positive-signal falsification)
import numpy as np, os, csv, glob
for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[k] = "1"
FC = "/mnt/workspace/genaug/feature_cache/"
OUT = "/mnt/workspace/genaug/exp_v4/tables/figures/"
os.makedirs(OUT, exist_ok=True)

def zs(x):
    x = np.asarray(x, np.float32)
    return (x - x.mean(0)) / (x.std(0) + 1e-6)

# ---------- Fig 3: feature-space coordinates ----------
POOLS = [
    ("kadid",   "kadid_feat_v4.npz",   "scores"),
    ("csiq",    "csiq_feat_v4.npz",    "scores"),
    ("tid2013", "tid2013_feat_v4.npz", "scores"),
    ("live",    "live_feat_v4.npz",    "scores"),
    ("aug_gen", "augpool_gen_v1.npz",  "dmos"),
    ("aug_real","augpool_real_v1.npz", "dmos"),
]
Fs, labels, pools = [], [], []
for name, fn, skey in POOLS:
    d = np.load(FC + fn, allow_pickle=True)
    F = zs(d["feats"])
    s = np.asarray(d[skey], np.float32).ravel()
    if name == "live":  # LIVE DMOS -> unified quality: higher = better
        s = (s - s.min()) / (s.max() - s.min() + 1e-6)
        s = 1.0 - s
    Fs.append(F); labels.append(s); pools.append(np.array([name] * len(s)))
Fall = np.vstack(Fs); yall = np.concatenate(labels); pall = np.concatenate(pools)
# global PCA, z-score already applied per-pool; center again on stack
Fc = Fall - Fall.mean(0)
u, sv, vt = np.linalg.svd(Fc, full_matrices=False)
Z = Fc @ vt[:2].T
# quality_bin: 5 quantile bins over the pooled unified quality score
qs = np.quantile(yall, [0, 0.2, 0.4, 0.6, 0.8, 1.0])
def qbin(v):
    b = int(np.searchsorted(qs[1:-1], v, side="right")) + 1
    return min(b, 5)
bins = np.array([qbin(v) for v in yall])
p3 = OUT + "fig3_coordinates.csv"
with open(p3, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["pool", "dim1", "dim2", "quality_bin"])
    for p, z1, z2, qb in zip(pall, Z[:, 0], Z[:, 1], bins):
        w.writerow([p, "%.6f" % z1, "%.6f" % z2, int(qb)])
print("FIG3 rows=%d pools=%s var1=%.4f var2=%.4f" %
      (len(pall), sorted(set(pall.tolist())), sv[0]**2/sv.sum(), sv[1]**2/sv.sum()))
print("FIG3 bins=%s" % np.bincount(bins).tolist())

# ---------- Fig 1: EA25 positive-signal falsification ----------
# delta = quantile_aligned - default_cal, per (task, split_seed, seed)
rows = []
for fn in sorted(glob.glob("/mnt/workspace/genaug/exp_v4/tables/ea25_shards/ea25_n24_shard*.csv")):
    with open(fn) as f:
        for r in csv.DictReader(f):
            rows.append(r)
from collections import defaultdict
grp = defaultdict(dict)
for r in rows:
    key = (r["task"], int(r["split_seed"]), int(r["seed"]))
    grp[key][r["cond"]] = float(r["srcc"])
tasks = sorted(set(k[0] for k in grp))
p1 = OUT + "fig1_ea25_falsify.csv"
with open(p1, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["task", "split_seed", "delta_srcc", "n_seeds"])
    for task in tasks:
        bysplit = defaultdict(list)
        for (t, sp, sd), c in grp.items():
            if t == task and "quantile_aligned" in c and "default_cal" in c:
                bysplit[sp].append(c["quantile_aligned"] - c["default_cal"])
        cum = []
        for sp in sorted(bysplit):
            d = np.mean(bysplit[sp]); cum.append(np.mean(bysplit[sp]) if not cum else np.mean(cum + [np.mean(bysplit[sp])]))
            w.writerow([task, sp, "%.6f" % d, len(bysplit[sp])])
print("FIG1 tasks=%s splits=%s rows_written" % (tasks, sorted(bysplit)))
print("DONE")
