import os, sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
import re

# E-A21: where does quality information live in the augmentation pool?
# Two label-free diagnostics, both computable BEFORE training and without
# any target-domain label:
#   (1) probe_srcc : 5-fold CV ridge probe on frozen CLIP features.
#                    How linearly decodable is quality from the features at all.
#   (2) icc_ref    : between-reference share of label variance.
#                    icc near 1 means the labels only vary across content,
#                    i.e. augmentation adds content variety, not quality variety.
FC = "/mnt/workspace/genaug/feature_cache/"
OUT = "/mnt/workspace/genaug/exp_v4/tables/analysis"
os.makedirs(OUT, exist_ok=True)

_KADID_RE = re.compile(r"I(\d{1,3})[_-]", re.I)
_LIVE_RE = re.compile(r"img(\d+)", re.I)


def ref_of(name):
    b = os.path.basename(str(name))
    m = _KADID_RE.search(b)
    if m:
        return int(m.group(1))
    m = _LIVE_RE.search(b)
    if m:
        return int(m.group(1))
    m = re.match(r"^(\d+)", b)
    return int(m.group(1)) if m else -1


def load(fn):
    d = np.load(FC + fn, allow_pickle=True)
    return {k: d[k] for k in d.files}


def qvr(F, y):
    F = np.asarray(F, np.float64); y = np.asarray(y, np.float64)
    Fc = F - F.mean(0)
    total = float((Fc ** 2).sum())
    bins = np.quantile(y, np.linspace(0, 1, 11))
    bid = np.clip(np.digitize(y, bins[1:-1]), 0, 9)
    qm = np.vstack([Fc[bid == k].mean(0) for k in range(10)])
    qmc = qm - qm.mean(0)
    return float((qmc ** 2).sum()) / max(total, 1e-12)


def ridge_cv_srcc(F, y, seed=0, k=5):
    F = np.asarray(F, np.float32); y = np.asarray(y, np.float64)
    n = len(F)
    if n < 20:
        return np.nan
    pred = np.zeros(n)
    for tr, te in KFold(n_splits=k, shuffle=True, random_state=seed).split(F):
        mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-6
        m = RidgeCV(alphas=np.logspace(-2, 3, 12)).fit((F[tr] - mu) / sd, y[tr])
        pred[te] = m.predict((F[te] - mu) / sd)
    r = spearmanr(y, pred).correlation
    return float(0.0 if np.isnan(r) else r)


def icc_by_ref(y, refs):
    """Between-reference share of total label variance (one-way ANOVA ICC)."""
    y = np.asarray(y, np.float64)
    df = pd.DataFrame({"y": y, "r": refs})
    g = df.groupby("r")["y"]
    grand = y.mean()
    n_i = g.count().values.astype(float)
    m_i = g.mean().values.astype(float)
    ss_b = float((n_i * (m_i - grand) ** 2).sum())
    ss_t = float(((y - grand) ** 2).sum())
    return ss_b / max(ss_t, 1e-12)


def js_div(p, q, bins=20):
    p = np.asarray(p, float); q = np.asarray(q, float)
    lo, hi = min(p.min(), q.min()), max(p.max(), q.max())
    edges = np.linspace(lo, hi, bins + 1)
    ph, _ = np.histogram(p, bins=edges); qh, _ = np.histogram(q, bins=edges)
    ph = ph / max(ph.sum(), 1); qh = qh / max(qh.sum(), 1)
    mm = 0.5 * (ph + qh)
    def kl(a, b):
        msk = a > 0
        return float(np.sum(a[msk] * np.log(a[msk] / b[msk])))
    return 0.5 * kl(ph, mm) + 0.5 * kl(qh, mm)


SPEC = [
    ("kadid", "kadid_feat_v4.npz", "scores"),
    ("live", "live_feat_v4.npz", "scores"),
    ("csiq", "csiq_feat_v4.npz", "scores"),
    ("tid2013", "tid2013_feat_v4.npz", "scores"),
    ("aug_gen_kadid", "augpool_gen_v1.npz", "dmos"),
    ("aug_gen_live", "augpool_gen_live.npz", "dmos"),
    ("aug_real_kadid", "augpool_real_v1.npz", "dmos"),
]

rows = []
stored = {}
for name, fn, yk in SPEC:
    try:
        d = load(fn)
    except Exception as e:
        print("[ea21] skip %s (%s)" % (name, e), flush=True)
        continue
    F = np.asarray(d["feats"], np.float32)
    y = np.asarray(d[yk], np.float64).ravel()
    pk = "refs" if "refs" in d else ("paths" if "paths" in d else None)
    if pk is None:
        refs = np.arange(len(y))
    else:
        refs = np.array([ref_of(p) for p in d[pk]])
    nref = len(set(refs.tolist()))
    rows.append(dict(name=name, n=len(y), n_ref=nref, dim=F.shape[1],
                     qvr=qvr(F, y), probe_srcc=ridge_cv_srcc(F, y),
                     icc_ref=icc_by_ref(y, refs),
                     y_mean=float(y.mean()), y_std=float(y.std()),
                     y_q05=float(np.quantile(y, .05)), y_q95=float(np.quantile(y, .95))))
    stored[name] = y
    print("[ea21] %-15s n=%5d ref=%4d qvr=%.2e probe=%+.4f icc=%+.3f" % (
        name, len(y), nref, rows[-1]["qvr"], rows[-1]["probe_srcc"], rows[-1]["icc_ref"]),
        flush=True)

df = pd.DataFrame(rows)
extra = []
for a, b in [("kadid", "aug_gen_kadid"), ("live", "aug_gen_live"), ("kadid", "aug_real_kadid")]:
    if a in stored and b in stored:
        extra.append(dict(name="JS_%s__%s" % (a, b), n=0, n_ref=0, dim=0, qvr=np.nan,
                          probe_srcc=np.nan, icc_ref=np.nan, y_mean=js_div(stored[a], stored[b]),
                          y_std=np.nan, y_q05=np.nan, y_q95=np.nan))
if extra:
    df = pd.concat([df, pd.DataFrame(extra)], ignore_index=True)
df.to_csv(os.path.join(OUT, "ea21_quality_degeneracy.csv"), index=False)
print(df.to_string(index=False), flush=True)
print("[ea21] WROTE ea21_quality_degeneracy.csv", flush=True)
