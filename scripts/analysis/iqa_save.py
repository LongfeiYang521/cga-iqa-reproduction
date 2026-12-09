"""iqa_save.py - GenAug-CLIP-IQA 统一结果保存器"""
import os, json
import numpy as np
from scipy import stats
from scipy.optimize import minimize

def fit_plcc(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    def l5(p, x):
        b1, b2, b3, b4, b5 = p
        z = np.clip(b2 * (x - b3), -50, 50)
        return b1 * (0.5 - 1.0 / (1.0 + np.exp(z))) + b4 * x + b5
    def mse(p):
        try: return float(np.mean((y_true - l5(p, y_pred)) ** 2))
        except: return 1e10
    best = None
    for _ in range(8):
        p0 = np.array([np.random.randn()*0.1, np.random.uniform(1,20),
                       np.median(y_pred), 0.1, np.median(y_true)])
        r = minimize(mse, p0, method="Nelder-Mead",
                     options={"maxiter":5000, "xatol":1e-8, "fatol":1e-8})
        if best is None or r.fun < best.fun: best = r
    return float(np.corrcoef(y_true, l5(best.x, y_pred))[0,1])

def compute_all_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    assert len(y_true) == len(y_pred), f"gt/pred长度不一致: {len(y_true)} vs {len(y_pred)}"
    srcc, _ = stats.spearmanr(y_true, y_pred)
    krcc, _ = stats.kendalltau(y_true, y_pred)
    plcc = fit_plcc(y_true, y_pred)
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    return {"n": int(len(y_true)), "SRCC": float(srcc), "PLCC": float(plcc),
            "KRCC": float(krcc), "RMSE": float(rmse)}

def save_condition(record_dir, name, gt, pred, extra=None):
    os.makedirs(record_dir, exist_ok=True)
    m = compute_all_metrics(gt, pred)
    rec = {"name": name, **m,
           "gt": [float(v) for v in np.asarray(gt).ravel()],
           "pred": [float(v) for v in np.asarray(pred).ravel()]}
    if extra: rec.update(extra)
    fp = os.path.join(record_dir, f"{name}.json")
    if os.path.exists(fp):
        i = 2
        while os.path.exists(os.path.join(record_dir, f"{name}_v{i}.json")): i += 1
        fp = os.path.join(record_dir, f"{name}_v{i}.json")
        rec["name"] = f"{name}_v{i}"
    with open(fp, "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=2)
    print(f"  [saved] {rec['name']:28s} SRCC={m['SRCC']:.4f} PLCC={m['PLCC']:.4f} "
          f"KRCC={m['KRCC']:.4f} RMSE={m['RMSE']:.4f}")
    return rec

def save_summary(record_dir, csv_name="all_conditions_metrics.csv"):
    import pandas as pd
    rows = []
    for fn in sorted(os.listdir(record_dir)):
        if not fn.endswith(".json"): continue
        with open(os.path.join(record_dir, fn), encoding="utf-8") as f:
            r = json.load(f)
        rows.append({k: r[k] for k in ("name","n","SRCC","PLCC","KRCC","RMSE") if k in r})
    if rows:
        df = pd.DataFrame(rows).sort_values("SRCC", ascending=False)
        fp = os.path.join(record_dir, csv_name)
        df.to_csv(fp, index=False)
        print(f"\n[summary] {fp}")
        print(df.to_string(index=False))
        return df
    print("[summary] 无记录")
    return None
