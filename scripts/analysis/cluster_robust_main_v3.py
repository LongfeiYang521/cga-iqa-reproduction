# -*- coding: utf-8 -*-
# 主设定 cluster-robust 检验 v3（诊断+映射+检验，heredoc 直建）
import os, csv, json, math
from collections import defaultdict

TAB = "/mnt/workspace/genaug/exp_v4/tables"
MAIN = os.path.join(TAB, "gpu_main.csv")

def show_rows(cand, limit=5):
    with open(cand, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    print("    header:", rows[0] if rows else "(empty)", "| rows:", len(rows)-1)
    for r in rows[1:1+limit]:
        print("    ", [str(x)[:40] for x in r])
    return rows

def diagnose():
    print("=== 1. gpu_main 配对诊断 ===")
    groups = defaultdict(dict)
    with open(MAIN, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            groups[row["line"]][row["seed"]] = float(row["srcc"])
    print("lines:", sorted(groups.keys()))
    base, gen = groups.get("baseline", {}), groups.get("gen_w03", {})
    common = sorted(set(base) & set(gen), key=lambda s: int(s) if str(s).lstrip("-").isdigit() else 0)
    print("baseline seeds:", len(base), "gen_w03 seeds:", len(gen), "common:", len(common))
    ds = []
    print("  seed | baseline | gen_w03 | delta")
    for s in common[:12]:
        d = gen[s] - base[s]
        ds.append(d)
        print("  ", s, "|", round(base[s],4), "|", round(gen[s],4), "|", round(d,4))
    alld = [gen[s]-base[s] for s in common]
    print("MEAN DELTA over common seeds:", round(sum(alld)/len(alld), 6))
    print("  (稿件主线声称 +0.0302；若此处不符，检查是否读错文件/列)")

    print("\n=== 2. 候选 split 映射表结构 ===")
    cands = []
    for dp, dns, fns in os.walk(TAB):
        for f in fns:
            if f.lower().endswith(".csv") and any(k in f.lower() for k in ["split", "seed", "ref"]):
                cands.append(os.path.join(dp, f))
    for cand in sorted(cands):
        print("\n  ---", cand.replace(TAB+"/", ""))
        try: show_rows(cand, 3)
        except Exception as e: print("    error:", e)
    return groups, common, cands

def main():
    groups, common, cands = diagnose()
    print("\n=== 3. 尝试自动匹配 seed->split ===")
    mapping = None
    prefer = [os.path.join(TAB, "supp_q2_q2_split_split.csv"),
              os.path.join(TAB, "supp_EA19_seed_split.csv")]
    ordered = [p for p in prefer if os.path.isfile(p)] + [c for c in sorted(cands) if c not in prefer]
    for cand in ordered:
        try:
            with open(cand, newline="", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            if not rows: continue
            hdr = list(rows[0].keys())
            seed_col = next((h for h in hdr if "seed" in h.lower()), None)
            split_col = next((h for h in hdr if "split" in h.lower() or "cluster" in h.lower() or "ref" in h.lower()), None)
            if seed_col and split_col:
                smap = {str(r[seed_col]).strip(): str(r[split_col]).strip() for r in rows}
                hit = sum(1 for s in common if s in smap)
                print(f"  candidate {cand.replace(TAB+'/','')}: seed_col={seed_col} split_col={split_col} hit={hit}/{len(common)}")
                if hit >= len(common)*0.8 and mapping is None:
                    mapping = (cand, smap, seed_col, split_col)
        except Exception as e:
            print("  skip:", cand, e)
    if not mapping:
        print("[JUDGE: NO_MAPPING] 没有找到覆盖 >=80% seed 的映射表")
        print("请把上面第 2 节所有候选表的 header + 前3行发回，我写精确解析版")
        return
    cand, smap, scol, ccol = mapping
    print("USING:", cand.replace(TAB+"/",""), "seed->split hit OK")

    base, gen = groups["baseline"], groups["gen_w03"]
    pairs = [(gen[s]-base[s], smap[s]) for s in common if s in smap]
    d = [p[0] for p in pairs]; cl = [p[1] for p in pairs]
    print("\n=== 4. Cluster-robust 检验 ===")
    print("n pairs:", len(d), "n clusters:", len(set(cl)))
    cm = defaultdict(list)
    for v, c in zip(d, cl): cm[c].append(v)
    means = [sum(vs)/len(vs) for vs in cm.values()]
    k = len(means); mbar = sum(means)/k
    vb = sum((m-mbar)**2 for m in means)/(k-1) if k>1 else 0
    se = math.sqrt(vb/k) if vb>0 else 0
    t = mbar/se if se>0 else float("inf")
    print("cluster mean delta:", round(mbar,6), "SE:", round(se,6), "t:", round(t,4), "df:", k-1)
    # wild cluster bootstrap
    import random
    random.seed(42)
    B=5000; obs=abs(mbar); cnt=0
    for _ in range(B):
        w = {c: random.choice([-1,1]) for c in cm}
        bm = [sum(v*w[c] for v in cm[c])/len(cm[c]) for c in cm]
        if abs(sum(bm)/k) >= obs: cnt+=1
    p_wcb=(cnt+1)/(B+1)
    print("WCB p (B=%d):"%B, round(p_wcb,6))
    sig = (t>0 and p_wcb<0.05)
    print("[JUDGE:]", "CLUSTER-ROBUST POSITIVE" if sig else "CLUSTER NOT SIGNIFICANT (收窄为 run-level)")
    out = os.path.join(TAB, "analysis", "p1_cluster_robust_main_v3.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({"n_pairs":len(d),"n_clusters":k,"cluster_mean":round(mbar,6),
               "se":round(se,6),"t":round(t,4),"df":k-1,"p_wcb":round(p_wcb,6),
               "verdict":"POSITIVE" if sig else "NOT_SIG"}, open(out,"w"), indent=2)
    print("[DONE]", out)

if __name__ == "__main__":
    main()
