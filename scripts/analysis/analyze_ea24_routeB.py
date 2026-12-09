import os, sys, glob
import numpy as np
import pandas as pd
from scipy import stats

# E-A24 route B analysis: few-shot target calibration.
# Contrast family: each cell - base (ABS).
# Positive-result verdict: an fs* cell has cluster q<0.05 AND positive mean
# in >=2 transfer directions (for SRCC).
TAB = "/mnt/workspace/genaug/exp_v4/tables"
SH = os.path.join(TAB, "ea24_shards")
OUT = os.path.join(TAB, "analysis")
os.makedirs(OUT, exist_ok=True)

CELLS = ["coral_only", "fs5", "fs10", "fs20", "fs20_coral"]
METRICS = ["srcc", "plcc"]
NBOOT = 5000


def bh(p):
    p = np.asarray(p, float)
    n = len(p)
    o = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        val = p[o[i]] * n / (i + 1)
        prev = min(prev, val)
        q[o[i]] = prev
    return np.clip(q, 0, 1)


def boot_ci(vals, nb=NBOOT, seed=0):
    vals = np.asarray(vals, float)
    rng = np.random.RandomState(seed)
    n = len(vals)
    if n < 3:
        return (np.nan, np.nan, np.nan)
    m = vals[rng.randint(0, n, size=(nb, n))].mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    p = 2.0 * min((m <= 0).mean(), (m >= 0).mean())
    return (float(lo), float(hi), float(min(p, 1.0)))


def seed_of(*parts):
    import zlib
    s = "|".join(str(p) for p in parts)
    return int(zlib.crc32(s.encode("utf8")) % 100000)


def main():
    fs = sorted(glob.glob(os.path.join(SH, "ea24_shard*.csv")))
    if not fs:
        print("[ea24] NO SHARDS FOUND", flush=True)
        return
    df = pd.concat([pd.read_csv(f, on_bad_lines="skip") for f in fs], ignore_index=True)
    df = df.drop_duplicates(subset=["dir", "split", "seed", "cell"], keep="last")
    print("[ea24] shards=%d rows=%d dirs=%d splits=%d seeds=%d cells=%d" % (
        len(fs), len(df), df["dir"].nunique(), df["split"].nunique(),
        df["seed"].nunique(), df["cell"].nunique()), flush=True)
    if "base" not in set(df["cell"].astype(str)):
        print("[ea24] base cell missing yet", flush=True)
        return

    rows = []
    for metric in METRICS:
        for dname, g in df.groupby("dir"):
            piv = g.pivot_table(index=["split", "seed"], columns="cell",
                                values=metric, aggfunc="mean")
            if "base" not in piv.columns:
                continue
            base = piv["base"]
            for cell in CELLS:
                if cell not in piv.columns:
                    continue
                diff = (piv[cell] - base).dropna()
                if len(diff) < 8:
                    continue
                arr = diff.values.astype(float)
                cl = diff.groupby(level=0).mean()
                t, p_run = stats.ttest_1samp(arr, 0.0)
                try:
                    _, p_wil = stats.wilcoxon(arr)
                except Exception:
                    p_wil = np.nan
                tc, pc = stats.ttest_1samp(cl.values, 0.0)
                lo, hi, p_boot = boot_ci(cl.values, seed=seed_of(dname, cell, metric))
                rows.append(dict(metric=metric, dir=dname, cell=cell,
                                 n=len(arr), k=len(cl), mean=float(arr.mean()),
                                 sd=float(arr.std(ddof=1)), t=float(t), p_run=float(p_run),
                                 p_wilcoxon=float(p_wil), cluster_mean=float(cl.mean()),
                                 t_cluster=float(tc), p_cluster=float(pc),
                                 boot_lo=lo, boot_hi=hi, p_boot=p_boot,
                                 wins=int((arr > 0).sum()), splits_pos=int((cl > 0).sum()),
                                 level=float(piv[cell].mean()),
                                 level_base=float(piv["base"].mean())))
    res = pd.DataFrame(rows)
    res["q_run"] = np.nan
    res["q_cluster"] = np.nan
    for m, idx in res.groupby("metric").groups.items():
        sub = res.loc[idx]
        res.loc[idx, "q_run"] = bh(sub["p_run"].values)
        res.loc[idx, "q_cluster"] = bh(sub["p_cluster"].fillna(1.0).values)
    res.to_csv(os.path.join(OUT, "ea24_routeB_summary.csv"), index=False)

    lines = ["# E-A24 route B: few-shot target calibration", "",
             "Units: 10 splits x 5 seeds. Cluster = split (k=10). Bootstrap %d reps." % NBOOT,
             "Contrast = cell - base (ABS). q_run/q_cluster BH-FDR within each metric family.", ""]
    for metric in METRICS:
        sub = res[res["metric"] == metric]
        if not len(sub):
            continue
        lines += ["## %s" % metric.upper(), "",
                  "| dir | cell | mean d | 95% CI(boot) | p_run | q_run | p_cl | q_cl | win | splits+ | level | base |",
                  "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for _, r in sub.iterrows():
            lines.append("| %s | %s | %+0.4f | [%+0.4f,%+0.4f] | %.3g | %.3g | %.3g | %.3g | %d/%d | %d/%d | %.4f | %.4f |" % (
                r["dir"], r["cell"], r["mean"], r["boot_lo"], r["boot_hi"], r["p_run"],
                r["q_run"], r["p_cluster"], r["q_cluster"], r["wins"], r["n"],
                r["splits_pos"], r["k"], r["level"], r["level_base"]))
        lines.append("")
    with open(os.path.join(OUT, "ea24_routeB_report.md"), "w") as f:
        f.write("\n".join(lines))

    print("\n[ea24] === cells with cluster q<0.05 and positive mean ===", flush=True)
    hit = res[(res["q_cluster"] < 0.05) & (res["mean"] > 0)]
    print(hit[["metric", "dir", "cell", "mean", "q_cluster"]].to_string(index=False)
          if len(hit) else "  NONE", flush=True)

    # Positive-result verdict (SRCC).
    # METHOD NOTE (fixed 2026-12-01): fs* applies a strict monotone rank mapping
    # to predictions, which CANNOT change Spearman SRCC (only PLCC).  The mechanism
    # that actually changes ranking is CORAL feature alignment.  Therefore the
    # primary verdict checks the CORAL cells; fs* is reported as an ablation only.
    print("\n[ea24] === PRIMARY VERDICT (SRCC, CORAL feature alignment) ===", flush=True)
    ok = False
    for cell in ["coral_only", "fs20_coral"]:
        s = res[(res["metric"] == "srcc") & (res["cell"] == cell) &
                (res["q_cluster"] < 0.05) & (res["mean"] > 0)]
        ndir = s["dir"].nunique()
        print("  %-12s dirs_pass=%d %s" % (cell, ndir, sorted(s["dir"].tolist())), flush=True)
        if ndir >= 2:
            ok = True
    print("  VERDICT=%s" % ("POSITIVE_GAIN_SUPPORTED" if ok else "NOT_YET_SUPPORTED"), flush=True)

    # Ablation: fs* rank-calibration cells (expected NO SRCC change by construction)
    print("\n[ea24] === ABLATION (SRCC, fs* monotone rank calibration) ===", flush=True)
    for cell in [c for c in CELLS if c.startswith("fs")]:
        s = res[(res["metric"] == "srcc") & (res["cell"] == cell) &
                (res["q_cluster"] < 0.05) & (res["mean"] > 0)]
        print("  %-12s dirs_pass=%d %s" % (cell, s["dir"].nunique(),
                                            sorted(s["dir"].tolist())), flush=True)

    print("\n[ea24] per-dir SRCC levels:", flush=True)
    for dname in sorted(df["dir"].unique()):
        s = df[df["dir"] == dname].groupby("cell")["srcc"].mean().sort_values(ascending=False)
        print("  %-12s %s" % (dname, "  ".join("%s=%.4f" % (k, v) for k, v in s.items())), flush=True)

    print("\n[ea24] WROTE %s" % os.path.join(OUT, "ea24_routeB_summary.csv"), flush=True)


if __name__ == "__main__":
    main()
