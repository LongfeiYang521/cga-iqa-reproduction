# -*- coding: utf-8 -*-
"""A2 小簇稳健性重算：wild cluster bootstrap + 随机化推断 + k=3/5 敏感性
数据源：本地逐运行表 tj_live_b32 / tj_tid2013_b32 / tj_csiq_b32 / supp_counterfactual_genpool
输出：exp_v4/tables/analysis/a2_small_cluster_inference.csv 与 .md
"""
import numpy as np, pandas as pd, os
from scipy import stats

BASE = os.path.dirname(os.path.abspath(__file__))
T = os.path.join(BASE, "exp_v4", "tables")
OUT = os.path.join(T, "analysis")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(42)
NB = 5000  # bootstrap 次数


def paired_delta(df, cond, metric="srcc"):
    """按 (split,seed) 配对，计算 cond - baseline 的 Δmetric"""
    key = ["split_seed", "seed"]
    piv = df.pivot_table(index=key, columns="cond", values=metric, aggfunc="mean").reset_index()
    if "baseline" not in piv.columns or cond not in piv.columns:
        return None
    piv["delta"] = piv[cond] - piv["baseline"]
    return piv[["split_seed", "seed", "delta"]].dropna()


def cluster_stats(d, k):
    """取前 k 个划分作簇，返回每簇均值序列"""
    g = d.groupby("split_seed")["delta"].mean()
    gk = g.iloc[:k]
    return gk.values, [int(x) for x in gk.index.tolist()]


def wild_cluster_bootstrap(gk, nb=NB):
    """Wild cluster bootstrap (Rademacher)。
    p 值用 null 受限残差 (e=gk, 因 H0: mean=0)；置信区间用非受限中心化残差 (e=gk-mean)。
    WCB 在 k 很小时缺识别力，需与随机化推断的最小可达 p 一并解读。
    """
    k = len(gk)
    if k < 2:
        return np.nan, (np.nan, np.nan)
    t_obs = gk.mean() / (gk.std(ddof=1) / np.sqrt(k) + 1e-12)
    W = rng.choice([-1.0, 1.0], size=(nb, k))
    # --- p 值：null 下残差就是 gk 本身 ---
    gb = W * gk
    tb = gb.mean(axis=1) / (gb.std(axis=1, ddof=1) / np.sqrt(k) + 1e-12)
    p = (np.abs(tb) >= np.abs(t_obs) - 1e-12).mean()
    # --- CI：非受限中心化残差，WCB percentile 反推 ---
    e = gk - gk.mean()
    eb = W * e
    tb_ci = eb.mean(axis=1) / (eb.std(axis=1, ddof=1) / np.sqrt(k) + 1e-12)
    lo, hi = np.percentile(tb_ci, [2.5, 97.5])
    se = gk.std(ddof=1) / np.sqrt(k)
    ci = (gk.mean() - hi * se, gk.mean() - lo * se)
    return p, ci


def randomization_inference(gk, nmc=20000):
    """随机化推断：在簇层面对 Δ 随机翻转符号， Monte Carlo 零分布"""
    k = len(gk)
    if k < 2:
        return np.nan
    t_obs = abs(gk.mean() / (gk.std(ddof=1) / np.sqrt(k) + 1e-12))
    S = rng.choice([-1.0, 1.0], size=(nmc, k))
    gs = S * gk
    tb = np.abs(gs.mean(axis=1) / (gs.std(axis=1, ddof=1) / np.sqrt(k) + 1e-12))
    return (tb >= t_obs - 1e-12).mean()


def analyze_one(name, fpath, conds):
    df = pd.read_csv(fpath)
    rows = []
    for cond in conds:
        d = paired_delta(df, cond)
        if d is None or len(d) < 5:
            continue
        for k in [3, 5]:
            gk, splits = cluster_stats(d, k)
            if len(gk) < 2:
                continue
            t, p_t = stats.ttest_1samp(gk, 0.0)
            p_wcb, ci = wild_cluster_bootstrap(gk)
            p_ri = randomization_inference(gk)
            # 符号翻转随机化推断的理论最小双侧 p = 2 / 2^k
            p_min = 2.0 / (2 ** k)
            rows.append(dict(
                source=name, cond=cond, metric="srcc", k=k, splits=",".join(map(str, splits)),
                n_units=len(d), cmean=round(float(gk.mean()), 6),
                t=round(float(t), 4), p_cluster_t=round(float(p_t), 6),
                p_wcb=round(float(p_wcb), 6), p_rand=round(float(p_ri), 6),
                p_rand_min=round(float(p_min), 6),
                ci_lo=round(float(ci[0]), 6), ci_hi=round(float(ci[1]), 6),
                verdict="稳健" if (p_wcb < 0.05 and p_ri < 0.05 and p_min < 0.05) else "小簇不可判",
            ))
    return rows


def main():
    all_rows = []
    # 主方向三张表 + 反事实表
    jobs = [
        ("tj_live_b32", os.path.join(T, "topjournal", "tj_live_b32.csv"),
         ["gen_cal", "gen_cal_sel", "gen_raw", "gen_sel", "gen_ot_sel", "real_count"]),
        ("tj_tid2013_b32", os.path.join(T, "topjournal", "tj_tid2013_b32.csv"),
         ["gen_cal", "gen_cal_sel", "gen_raw", "gen_sel", "gen_ot_sel"]),
        ("tj_csiq_b32", os.path.join(T, "topjournal", "tj_csiq_b32.csv"),
         ["gen_cal_sel", "gen_raw", "real_count"]),
        ("counterfactual", os.path.join(T, "topjournal", "supp_counterfactual_genpool.csv"),
         ["gen_cal_sel", "random_label", "wrong_cal"]),
    ]
    for name, path, conds in jobs:
        if not os.path.exists(path):
            print("MISS", path)
            continue
        all_rows += analyze_one(name, path, conds)

    out = pd.DataFrame(all_rows)
    csv_path = os.path.join(OUT, "a2_small_cluster_inference.csv")
    out.to_csv(csv_path, index=False, encoding="utf-8-sig")

    # 生成 Markdown
    lines = ["# A2 小簇稳健性重算（wild cluster bootstrap + 随机化推断）", "",
             "> 数据源：本地逐运行表。簇 = split_seed；k=3/5 两档。",
             "> WCB=Rademacher wild cluster bootstrap (5000次，p 值用 null 受限残差，CI 用中心化残差)；",
             "> RI=符号翻转随机化推断 (20000次)。",
             "> **关键判据**：符号翻转 RI 在 k=3 时理论最小双侧 p=2/8=0.25，k=5 时为 2/32=0.0625，",
             "> 均不可能达到 0.05。因此小簇下任何稳健性宣称都无法通过非参数推断支持，",
             "> 必须降级为方向性支持并如实报告该识别力限制。参数化簇 t 检验的 p 在小簇下不可靠。", ""]
    for name, _, conds in jobs:
        sub = out[out["source"] == name]
        if sub.empty:
            continue
        lines += [f"## {name}", "",
                  "| cond | k | 划分 | cmean ΔSRCC | t | 簇t p | WCB p | RI p | RI最小p | 95%CI(WCB) | 判定 |",
                  "|---|---:|---|---:|---:|---:|---:|---:|---:|---|---|"]
        for _, r in sub.iterrows():
            lines.append(
                f"| {r['cond']} | {r['k']} | {r['splits']} | {r['cmean']:+.4f} | {r['t']:+.3f} | "
                f"{r['p_cluster_t']:.4f} | {r['p_wcb']:.4f} | {r['p_rand']:.4f} | "
                f"{r['p_rand_min']:.4f} | [{r['ci_lo']:+.4f},{r['ci_hi']:+.4f}] | {r['verdict']} |")
        lines.append("")
    md_path = os.path.join(OUT, "a2_small_cluster_inference.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("A2_DONE rows=%d" % len(out))
    print(out[["source", "cond", "k", "cmean", "p_wcb", "p_rand", "verdict"]].to_string(index=False))
    print("CSV:", csv_path)
    print("MD:", md_path)


if __name__ == "__main__":
    main()
