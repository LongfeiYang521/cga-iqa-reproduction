#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E-A25 分析：合并原 E-A8/E-A16 split 与新 E-A25 split，
对 quantile_aligned - default_cal 做 run 级与 split 簇级推断。
检验正收益主线随 k=5 -> k=25 是否更稳健。"""
import glob, os, zlib
import numpy as np
import pandas as pd
from scipy import stats

GEN = "/mnt/workspace/genaug/exp_v4/tables"
OUT = os.path.join(GEN, "analysis")
os.makedirs(OUT, exist_ok=True)

COND_Q = "quantile_aligned"
COND_D = "default_cal"
COND_B = "baseline"
COND_M = "mean_shift"
TASKS = ["kadid2csiq", "live2csiq"]


def load(patterns, task_rename=None):
    dfs = []
    for pat in patterns:
        for f in sorted(glob.glob(pat)):
            try:
                d = pd.read_csv(f, on_bad_lines="skip")
            except Exception:
                continue
            if "task" not in d.columns:
                continue
            dfs.append(d)
    if not dfs:
        return pd.DataFrame()
    df = pd.concat(dfs, ignore_index=True)
    return df


def bh(pvals):
    p = np.asarray(pvals, float)
    n = len(p)
    if n == 0:
        return np.array([])
    order = np.argsort(p)
    q = np.empty(n, float)
    prev = 1.0
    for rank in range(n - 1, -1, -1):
        i = order[rank]
        prev = min(prev, p[i] * n / (rank + 1))
        q[i] = prev
    return q


def boot_ci_cluster(pairs_by_split, nboot=4000, seed=2026):
    """pairs_by_split: list of arrays (each cluster's per-split mean delta)."""
    rs = np.random.RandomState(seed)
    clusters = [np.asarray(v, float) for v in pairs_by_split if len(v) > 0]
    if not clusters:
        return (np.nan, np.nan)
    means = []
    for _ in range(nboot):
        idx = rs.randint(0, len(clusters), len(clusters))
        vals = np.concatenate([clusters[i] for i in idx])
        means.append(float(np.mean(vals)))
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def cluster_test(df, task, metric, c1, c2):
    sub = df[(df["task"] == task) & (df["cond"].isin([c1, c2]))]
    if metric not in sub.columns:
        return None
    piv = sub.pivot_table(index=["split_seed", "seed"], columns="cond", values=metric)
    if c1 not in piv.columns or c2 not in piv.columns:
        return None
    piv = piv.dropna(subset=[c1, c2])
    if len(piv) < 4:
        return None
    d = (piv[c1] - piv[c2]).values
    # run-level paired t
    t_run, p_run = stats.ttest_1samp(d, 0.0)
    try:
        p_w = stats.wilcoxon(d).pvalue
    except Exception:
        p_w = np.nan
    # cluster by split_seed
    tmp = pd.DataFrame({"split_seed": piv.index.get_level_values(0), "d": d})
    per_split = tmp.groupby("split_seed")["d"].mean()
    k = len(per_split)
    t_cl, p_cl = stats.ttest_1samp(per_split.values, 0.0)
    lo, hi = boot_ci_cluster([g.values for _, g in tmp.groupby("split_seed")["d"]])
    return dict(task=task, metric=metric, contrast="%s-%s" % (c1, c2),
                n_run=len(d), mean=float(d.mean()), std=float(d.std()),
                p_run=float(p_run), p_wilcoxon=float(p_w),
                k_cluster=int(k), p_cluster=float(p_cl),
                ci_lo=lo, ci_hi=hi,
                winrate=float((d > 0).mean()))


def main():
    # 合并三个来源：ea8(4方向), ea16(2方向), ea25(2方向,新split)
    df = load([
        os.path.join(GEN, "ea8_shards", "*.csv"),
        os.path.join(GEN, "ea16_shards", "*.csv"),
        os.path.join(GEN, "ea25_shards", "*.csv"),
    ])
    if df.empty:
        print("[ea25] NO DATA")
        return
    df = df[df["task"].isin(TASKS)]
    # 去重：同 (task,split_seed,seed,cond) 保留最后
    df = df.drop_duplicates(subset=["task", "split_seed", "seed", "cond"], keep="last")
    print("[ea25] rows=%d dirs=%s" % (len(df), sorted(df["task"].unique().tolist())), flush=True)
    # 完整性过滤：只保留 4 个 cond 齐全的 (task,split_seed,seed) 单元，
    # 否则中途写入的半成品会污染配对，导致均值失真。
    need = {COND_Q, COND_D, COND_B, COND_M}
    cnt = df.groupby(["task", "split_seed", "seed"])["cond"].nunique()
    complete = cnt[cnt >= len(need)].reset_index()[["task", "split_seed", "seed"]]
    df = df.merge(complete, on=["task", "split_seed", "seed"], how="inner")
    n_units = len(complete)
    print("[ea25] complete_units=%d (需 %d cond/unit)" % (n_units, len(need)), flush=True)
    for task in TASKS:
        sub = complete[complete["task"] == task]
        splits = sorted(sub["split_seed"].unique().tolist())
        print("[ea25]   %s units=%d splits=%d-%d" %
              (task, len(sub), min(splits) if splits else -1, max(splits) if splits else -1), flush=True)

    rows = []
    for task in TASKS:
        for metric in ["srcc", "plcc"]:
            for c1, c2 in [(COND_Q, COND_D), (COND_Q, COND_B), (COND_D, COND_B), (COND_M, COND_D)]:
                r = cluster_test(df, task, metric, c1, c2)
                if r:
                    rows.append(r)
    res = pd.DataFrame(rows)
    if res.empty:
        print("[ea25] NO RESULTS")
        return
    # BH-FDR 按 contrast 族
    res["q_cluster"] = np.nan
    for metric in ["srcc", "plcc"]:
        m = res["metric"] == metric
        res.loc[m, "q_cluster"] = bh(res.loc[m, "p_cluster"].values)

    outcsv = os.path.join(OUT, "ea25_contrasts.csv")
    res.to_csv(outcsv, index=False)

    lines = ["# E-A25 正收益主线加固分析（split 5->25）", ""]
    lines.append("数据源：E-A8 + E-A16 + E-A25 合并，按 (task,split_seed,seed,cond) 去重。")
    lines.append("")
    lines.append("## 主对比：quantile_aligned − default_cal")
    lines.append("")
    lines.append("| 方向 | 指标 | Δ均值 | run p | Wilcoxon p | k簇 | 簇 p | BH q | 95%CI簇 | 胜率 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---|---:|")
    main_con = res[res["contrast"] == "%s-%s" % (COND_Q, COND_D)]
    for _, r in main_con.iterrows():
        lines.append("| %s | %s | %+.4f | %.4g | %.4g | %d | %.4g | %.4g | [%.4f,%.4f] | %.2f |" %
                     (r["task"], r["metric"], r["mean"], r["p_run"], r["p_wilcoxon"],
                      r["k_cluster"], r["p_cluster"], r["q_cluster"], r["ci_lo"], r["ci_hi"], r["winrate"]))
    lines.append("")
    lines.append("## 对照：default_cal − baseline（默认校准是否有害）")
    lines.append("")
    lines.append("| 方向 | 指标 | Δ均值 | run p | k簇 | 簇 p |")
    lines.append("|---|---|---:|---:|---:|---:|")
    ctrl = res[res["contrast"] == "%s-%s" % (COND_D, COND_B)]
    for _, r in ctrl.iterrows():
        lines.append("| %s | %s | %+.4f | %.4g | %d | %.4g |" %
                     (r["task"], r["metric"], r["mean"], r["p_run"], r["k_cluster"], r["p_cluster"]))
    lines.append("")

    # 判定
    strong = main_con[(main_con["q_cluster"] < 0.05) & (main_con["mean"] > 0)]
    n_dir_srcc = strong[strong["metric"] == "srcc"]["task"].nunique()
    n_any = strong["task"].nunique()
    # 完整性门槛：只有两方向都覆盖到扩展 split(>=106) 且 unit 数达标时，才给强判定
    full = all(
        (complete[complete["task"] == t]["split_seed"].max() or 0) >= 106
        for t in TASKS
    ) and n_units >= 400
    if not full:
        verdict = "IN_PROGRESS_NOT_FINAL"
    elif n_dir_srcc >= 2:
        verdict = "SRCC_TWO_DIR_CLUSTER_STRONG"
    elif n_any >= 2:
        verdict = "POSITIVE_TWO_DIR_MIXED_METRIC"
    elif n_any >= 1:
        verdict = "POSITIVE_ONE_DIR_ONLY"
    else:
        verdict = "NOT_SUPPORTED"
    lines.append("## 判定")
    lines.append("")
    lines.append("- 数据完整性门槛(两方向覆盖split>=106且unit>=400)：%s" % ("达标" if full else "未达标，判定仅供进行中参考"))
    lines.append("")
    lines.append("- BH-FDR 后簇级稳健正收益(q<0.05且均值>0)的方向数：%d" % n_any)
    lines.append("- 其中 SRCC 稳健正的方向数：%d" % n_dir_srcc)
    lines.append("- **VERDICT=%s**" % verdict)
    lines.append("")
    report = "\n".join(lines)
    with open(os.path.join(OUT, "ea25_report.md"), "w") as f:
        f.write(report)
    print(report, flush=True)
    print("[ea25] REPORT_OK rows=%d verdict=%s" % (len(res), verdict), flush=True)


if __name__ == "__main__":
    main()
