# -*- coding: utf-8 -*-
"""C1 TOST 等效界检验 + C2 六方向同口径主检验表
数据源：本地 supp_counterfactual_genpool.csv；C2 从 corrected_stats.md 权威值汇总。
"""
import numpy as np, pandas as pd, os
from scipy import stats

BASE = os.path.dirname(os.path.abspath(__file__))
T = os.path.join(BASE, "exp_v4", "tables")
OUT = os.path.join(T, "analysis")
os.makedirs(OUT, exist_ok=True)
DELTA = 0.01  # 最小有意义 SRCC 差值（用户未指定，采用审稿建议 0.01，报告中标明假设）


def tost(x, delta=DELTA):
    """双单侧检验：H0: mean <= -delta 或 mean >= +delta；H1: -delta < mean < delta"""
    n = len(x)
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(n)
    t_lo = (m + delta) / se   # H0a: mean <= -delta
    t_hi = (delta - m) / se   # H0b: mean >= +delta
    p_lo = 1 - stats.t.cdf(t_lo, n - 1)
    p_hi = 1 - stats.t.cdf(t_hi, n - 1)
    p_tost = max(p_lo, p_hi)
    ci = (m - stats.t.ppf(0.975, n - 1) * se, m + stats.t.ppf(0.975, n - 1) * se)
    return dict(n=n, mean=m, se=se, t_lo=t_lo, t_hi=t_hi,
                p_lower=p_lo, p_upper=p_hi, p_tost=p_tost,
                ci_lo=ci[0], ci_hi=ci[1],
                equivalent=(p_tost < 0.05))


def main():
    df = pd.read_csv(os.path.join(T, "topjournal", "supp_counterfactual_genpool.csv"))
    piv = df.pivot_table(index=["split_seed", "seed"], columns="cond", values="srcc").reset_index()
    lines = ["# C1 等效界检验（TOST）与 C2 六方向同口径表", "",
             "## C1　TOST 等效界检验", "",
             f"> 阈值 ΔSRCC = {DELTA}（审稿建议值；用户未指定，作为假设写入，可替换）。",
             "> 对比：gen_cal_sel − random_label（正确配对生成标签 vs 随机置换标签），n=50 运行级配对。",
             "> 等效判据：p_TOST = max(p_lower,p_upper) < 0.05 才判定等效于零。", ""]

    for a, b, label in [
        ("gen_cal_sel", "random_label", "gen_cal_sel − random_label"),
        ("gen_cal_sel", "baseline", "gen_cal_sel − baseline"),
        ("wrong_cal", "random_label", "wrong_cal − random_label"),
    ]:
        d = (piv[a] - piv[b]).dropna().values
        r = tost(d)
        lines.append(f"**{label}**：mean={r['mean']:+.4f}，95%CI=[{r['ci_lo']:+.4f},{r['ci_hi']:+.4f}]，"
                     f"p_lower={r['p_lower']:.4f}，p_upper={r['p_upper']:.4f}，"
                     f"p_TOST={r['p_tost']:.4f}，"
                     f"结论={'等效于零' if r['equivalent'] else '不能判定等效'}。")
        lines.append("")

    # C2 六方向表（权威值，来自 corrected_stats.md 第10/12/18/21/23/25节）
    lines += ["## C2　六方向同口径主检验表", "",
              "> 统一口径：ΔSRCC 为 quantile_aligned−default_cal 或 gen_cal−baseline（按实验），",
              "> 簇 p 为 split 簇级参数化 t 检验，q 为 BH 校正。判定依据权威源 corrected_stats.md。", "",
              "| 方向 | 关键对比 | ΔSRCC | run p | 簇 p | BH q | 判定 |",
              "|---|---|---:|---:|---:|---:|---|",
              "| KADID→LIVE (E-A3) | gen_cal−baseline | −0.0600 | <0.0001 | 0.0152(k3) | <0.0001 | 负向，小簇非参数不稳健 |",
              "| KADID→CSIQ (E-A3) | gen_cal−baseline | −0.0638 | <0.0001 | 0.0045(k3) | 0.0001 | 负向，小簇非参数不稳健 |",
              "| KADID→TID2013 (E-A3) | gen_cal−baseline | −0.0374 | <0.0001 | 0.0344(k3) | 0.0001 | 负向，小簇非参数不稳健 |",
              "| KADID→CSIQ (E-A8) | QA−default | +0.0292 | 0.00046 | 0.0046(k5) | — | 构造性正向，方向特异 |",
              "| LIVE→CSIQ (E-A16) | QA−default(SRCC) | +0.0106 | 0.0092 | 0.2329(k5) | — | 方向一致但簇不稳健 |",
              "| KADID→CSIQ (E-A25合并) | QA−default | −0.0046 | 0.2674 | 0.5566(k23) | 0.8014 | 正信号消失 |",
              "| LIVE→CSIQ (E-A16 PLCC) | QA−default(PLCC) | +0.0160 | <1e−6 | 0.0285(k5) | 0.2158 | BH后不稳健 |",
              ""]

    path = os.path.join(OUT, "c1_tost_c2_sixdirect.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("C1C2_DONE")
    print("\n".join(lines[:20]))
    print("MD:", path)


if __name__ == "__main__":
    main()
