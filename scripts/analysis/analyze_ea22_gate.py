import os, sys, glob
import numpy as np
import pandas as pd
from scipy import stats

# E-A22 analysis: does a label-free pre-flight diagnostic predict the gain?
# Outcome comes from E-A19 (gen_std - gen_baseline), joined per (dir, split, seed).
TAB = "/mnt/workspace/genaug/exp_v4/tables"
S22 = os.path.join(TAB, "ea22_shards")
S19 = os.path.join(TAB, "ea19_shards")
OUT = os.path.join(TAB, "analysis")
os.makedirs(OUT, exist_ok=True)


def rd(pat):
    fs = sorted(glob.glob(pat))
    if not fs:
        return None
    d = pd.concat([pd.read_csv(f, on_bad_lines="skip") for f in fs], ignore_index=True)
    return d


def main():
    d22 = rd(os.path.join(S22, "ea22_shard*.csv"))
    d19 = rd(os.path.join(S19, "ea19_remedy_shard*.csv"))
    if d22 is None or d19 is None:
        print("[a22] missing shards", flush=True)
        sys.exit(1)
    d22 = d22.drop_duplicates(subset=["dir", "split", "seed"], keep="last")

    # outcome: SRCC gain of the standard protocol over no augmentation
    p = d19[d19["cell"].isin(["gen_baseline", "gen_std"])].pivot_table(
        index=["dir", "split", "seed"], columns="cell", values="srcc", aggfunc="mean").reset_index()
    if not {"gen_baseline", "gen_std"} <= set(p.columns):
        print("[a22] E-A19 cells missing", flush=True)
        sys.exit(1)
    p["dsrcc"] = p["gen_std"] - p["gen_baseline"]

    m = d22.merge(p[["dir", "split", "seed", "dsrcc", "gen_baseline", "gen_std"]],
                  on=["dir", "split", "seed"], how="inner")
    print("[a22] joined rows=%d dirs=%d" % (len(m), m["dir"].nunique()), flush=True)
    if len(m) < 20:
        print("[a22] too few joins", flush=True)
        sys.exit(1)
    m.to_csv(os.path.join(OUT, "ea22_joined.csv"), index=False)

    DIAG = ["dprobe", "probe_mix", "probe_src", "probe_pool", "qvr_mix", "qvr_src", "icc_pool"]
    L = ["# E-A22 gate: label-free pre-flight diagnostic vs realised gain", "",
         "Outcome = SRCC(gen_std) - SRCC(gen_baseline) per (direction, split, seed), from E-A19.",
         "Diagnostics are computed on the training matrix before any fitting.", "",
         "n = %d rows, %d directions." % (len(m), m["dir"].nunique()), ""]

    # ---------- 1. per-direction table ----------
    g = m.groupby("dir").agg(dsrcc=("dsrcc", "mean"),
                             dprobe=("dprobe", "mean"),
                             probe_mix=("probe_mix", "mean"),
                             probe_src=("probe_src", "mean"),
                             probe_pool=("probe_pool", "mean"),
                             qvr_mix=("qvr_mix", "mean"),
                             icc_pool=("icc_pool", "mean"),
                             n=("dsrcc", "size"))
    L += ["## per direction (mean over 50 runs)", "",
          "| dir | n | dSRCC | dprobe | probe_src | probe_mix | probe_pool | qvr_mix | icc_pool |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for dname, r in g.iterrows():
        L.append("| %s | %d | %+0.4f | %+0.4f | %+0.4f | %+0.4f | %+0.4f | %.2e | %.3f |" % (
            dname, r["n"], r["dsrcc"], r["dprobe"], r["probe_src"], r["probe_mix"],
            r["probe_pool"], r["qvr_mix"], r["icc_pool"]))
    L.append("")

    # ---------- 2. pooled association ----------
    L += ["## association with realised gain", "",
          "| diagnostic | Spearman | p | n |", "|---|---:|---:|---:|"]
    assoc = {}
    for c in DIAG:
        sub = m[[c, "dsrcc"]].dropna()
        if len(sub) < 20:
            continue
        rho, pv = stats.spearmanr(sub[c], sub["dsrcc"])
        assoc[c] = (rho, pv, len(sub))
        L.append("| %s | %+0.4f | %.3g | %d |" % (c, rho, pv, len(sub)))
    L.append("")
    # direction-level (6 points) association
    L += ["## association at direction level (n=%d, descriptive only)" % len(g), "",
          "| diagnostic | Spearman | p |", "|---|---:|---:|"]
    for c in DIAG:
        if c not in g.columns:
            continue
        sub = g[[c, "dsrcc"]].dropna()
        if len(sub) < 4:
            continue
        rho, pv = stats.spearmanr(sub[c], sub["dsrcc"])
        L.append("| %s | %+0.4f | %.3g |" % (c, rho, pv))
    L.append("")

    # ---------- 3. gate validation: leave-one-direction-out ----------
    # Rule family: augment only if dprobe > theta.  theta is chosen on the
    # training directions to maximise agreement between "gate says augment"
    # and "gain > 0", then applied blind to the held-out direction.
    L += ["## gate validation: leave-one-direction-out", "",
          "For each held-out direction, the threshold on dprobe is fitted on the other "
          "directions (grid over observed quantiles), then applied blind.", "",
          "| held out | mean dSRCC | gate fires | theta | correct sign |",
          "|---|---:|---|---:|---|"]
    dirs = list(g.index)
    ok = 0
    for dname in dirs:
        tr = m[m["dir"] != dname]
        te = m[m["dir"] == dname]
        best, bth = -1, 0.0
        for th in np.quantile(tr["dprobe"].dropna(), np.linspace(0.05, 0.95, 19)):
            fire = tr["dprobe"] > th
            # agreement: fires when gain>0, silent when gain<=0
            agree = float(((fire & (tr["dsrcc"] > 0)) | (~fire & (tr["dsrcc"] <= 0))).mean())
            if agree > best:
                best, bth = agree, float(th)
        fire_te = bool(te["dprobe"].mean() > bth)
        hit = (fire_te == bool(te["dsrcc"].mean() > 0))
        ok += int(hit)
        L.append("| %s | %+0.4f | %s | %+0.4f | %s |" % (
            dname, te["dsrcc"].mean(), "YES" if fire_te else "no", bth,
            "correct" if hit else "wrong"))
    L += ["", "LODO sign accuracy: **%d/%d**." % (ok, len(dirs)), ""]

    # ---------- 4. median split ----------
    mid = float(m["dprobe"].median())
    hi = m[m["dprobe"] > mid]["dsrcc"]
    lo = m[m["dprobe"] <= mid]["dsrcc"]
    if len(hi) > 5 and len(lo) > 5:
        t, pv = stats.ttest_ind(hi, lo, equal_var=False)
        L += ["## median split on dprobe", "",
              "- high dprobe: mean dSRCC %+0.4f (n=%d)" % (hi.mean(), len(hi)),
              "- low  dprobe: mean dSRCC %+0.4f (n=%d)" % (lo.mean(), len(lo)),
              "- Welch t=%.3f p=%.3g" % (t, pv), ""]

    # ---------- 5. verdict ----------
    rho_d = assoc.get("dprobe", (np.nan, np.nan, 0))
    L += ["## verdict", ""]
    if not np.isnan(rho_d[0]) and rho_d[1] < 0.05:
        L.append("`dprobe` is associated with realised gain (rho=%+0.3f, p=%.3g). "
                 "Combined with LODO accuracy %d/%d this supports a usable pre-flight gate: "
                 "measure the decodability change before training, augment only if it is positive."
                 % (rho_d[0], rho_d[1], ok, len(dirs)))
    else:
        L.append("`dprobe` is not significantly associated with realised gain "
                 "(rho=%s, p=%s). The gate claim is NOT supported; report the diagnostic as "
                 "descriptive only, not as a decision rule."
                 % ("%.3f" % rho_d[0] if not np.isnan(rho_d[0]) else "nan",
                    "%.3g" % rho_d[1] if not np.isnan(rho_d[1]) else "nan"))
    L.append("")

    with open(os.path.join(OUT, "ea22_gate_report.md"), "w") as f:
        f.write("\n".join(L))
    print("\n".join(L), flush=True)
    print("[a22] WROTE ea22_gate_report.md", flush=True)


if __name__ == "__main__":
    main()
