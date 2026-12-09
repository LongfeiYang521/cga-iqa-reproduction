#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SOTA 零样本/预训练迁移对比脚本 v3 (断点续跑 & 实时保存版)
协议对齐：KADID-10k (57/8/16 参考图划分, seed=42)，与主脚本完全一致。
"""
import os, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from pathlib import Path
from scipy.stats import spearmanr, pearsonr, kendalltau
from scipy.optimize import curve_fit

# ============= 路径常量（与主脚本一致）=============
DATA_DIR = Path("/mnt/workspace/genaug/datasets")
OUT_DIR  = Path("/mnt/workspace/genaug/exp_v4")
CSV_DIR  = OUT_DIR / "tables"
CSV_DIR.mkdir(parents=True, exist_ok=True)

# ============= 工具函数（与主脚本指标计算完全一致）=============
def logistic5(x, b1, b2, b3, b4, b5):
    return b1 * (0.5 - 1.0 / (1 + np.exp(b2 * (x - b3)))) + b4 * x + b5

def fit_plcc(y_true, y_pred):
    try:
        yt = np.asarray(y_true, dtype=np.float64)
        yp = np.asarray(y_pred, dtype=np.float64)
        beta0 = [np.max(yt)-np.min(yt), 10/(np.std(yp)+1e-6), np.mean(yp), 0.1, np.min(yt)]
        popt, _ = curve_fit(logistic5, yp, yt, p0=beta0, maxfev=20000)
        yp_fit = logistic5(yp, *popt)
        return pearsonr(yt, yp_fit)[0]
    except Exception:
        return pearsonr(y_true, y_pred)[0]

def metrics(y_true, y_pred):
    srcc = spearmanr(y_true, y_pred)[0]
    plcc = fit_plcc(y_true, y_pred)
    krcc = kendalltau(y_true, y_pred)[0]
    rmse = np.sqrt(np.mean((np.asarray(y_true)-np.asarray(y_pred))**2))
    return srcc, plcc, krcc, rmse

def split_by_ref(df, seed=42, n_val=8, n_test=16):
    rng = np.random.RandomState(seed)
    refs = sorted(df["ref_id"].unique())
    rng.shuffle(refs)
    val_refs  = set(refs[:n_val])
    test_refs = set(refs[n_val:n_val+n_test])
    train_refs = set(refs[n_val+n_test:])
    df_train = df[df["ref_id"].isin(train_refs)].reset_index(drop=True)
    df_val   = df[df["ref_id"].isin(val_refs)].reset_index(drop=True)
    df_test  = df[df["ref_id"].isin(test_refs)].reset_index(drop=True)
    return df_train, df_val, df_test

def load_kadid():
    csv_path = DATA_DIR / "kadid" / "dmos.csv"
    assert csv_path.exists(), f"未找到 {csv_path}"
    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    df["ref_id"] = df["ref_img"].apply(lambda v: f"I{int(v):02d}")
    img_root = DATA_DIR / "kadid" / "images"
    if not img_root.exists() or not list(img_root.glob("I01*.png")):
        img_root = DATA_DIR / "kadid" / "distorted_images"
    df["dist_path"] = df["dist_img"].apply(lambda s: str(img_root / s))
    return df

def load_dataset(dataset):
    if dataset == "kadid":
        return load_kadid()
    raise ValueError(f"暂不支持 dataset={dataset}")

def predict_zeroshot(model_name, paths, device, bs=8):
    import pyiqa
    lower_better_models = {"brisque", "niqe", "niqe_matlab", "pi", "ilniqe", "musiq-ava"}
    is_lower = model_name.lower() in lower_better_models

    big_models = {"musiq", "musiq-ava", "maniqa", "topiq_nr", "clipiqa", "clipiqa+",
                  "clipiqa+_rn50_512", "q-align", "qalign", "qalign_4k"}
    if model_name.lower() in big_models:
        bs = 1

    try:
        model = pyiqa.create_metric(model_name, device=device)
    except TypeError:
        try:
            model = pyiqa.create_metric(model_name)
            model = model.to(device)
        except Exception as e2:
            print(f"  [{model_name}] 模型加载失败: {e2}")
            return None
    except Exception as e2:
        print(f"  [{model_name}] 模型加载失败: {e2}")
        return None

    model.eval()
    scores = []
    fail_count = 0
    t0 = time.time()
    from torchvision import transforms
    tfm = transforms.Compose([transforms.ToTensor()])

    with torch.no_grad():
        for i in range(0, len(paths), bs):
            batch_paths = paths[i:i+bs]
            batch_imgs = []
            ok_idx = []
            for j, p in enumerate(batch_paths):
                try:
                    img = Image.open(p).convert("RGB")
                    t = tfm(img).unsqueeze(0)
                    batch_imgs.append(t)
                    ok_idx.append(j)
                except Exception as e:
                    fail_count += 1
                    scores.append(np.nan)
            if not batch_imgs:
                continue
            try:
                inp = torch.cat(batch_imgs, dim=0).to(device)
                out = model(inp)
                if isinstance(out, tuple):
                    out = out[0]
                out = out.detach().cpu().numpy().flatten()
                ptr = 0
                for j in range(len(batch_paths)):
                    if j in ok_idx:
                        scores.append(float(out[ptr]))
                        ptr += 1
            except RuntimeError as re:
                if "out of memory" in str(re).lower() or "CUDA" in str(re):
                    torch.cuda.empty_cache()
                    for j, p in enumerate(batch_paths):
                        if j not in ok_idx:
                            continue
                        try:
                            img = Image.open(p).convert("RGB")
                            t = tfm(img).unsqueeze(0).to(device)
                            out = model(t).detach().cpu().numpy().flatten()[0]
                            scores.append(float(out))
                        except Exception:
                            scores.append(np.nan)
                            fail_count += 1
                else:
                    for j in range(len(batch_paths)):
                        if j in ok_idx:
                            scores.append(np.nan)
                            fail_count += 1
            if (i // bs) % 50 == 0 and i > 0:
                elapsed = time.time() - t0
                print(f"  [{model_name}] {i}/{len(paths)}, {elapsed:.1f}s")

    scores = np.array(scores, dtype=np.float64)
    valid = ~np.isnan(scores)
    if valid.sum() < len(scores) * 0.5:
        print(f"  [{model_name}] 失败过多 ({(~valid).sum()}张), 跳过")
        return None
    scores[~valid] = np.nanmedian(scores)

    if is_lower:
        scores = -scores

    elapsed = time.time() - t0
    print(f"  [{model_name}] 完成 {len(scores)}张, 用时 {elapsed:.1f}s, 失败 {fail_count}张")
    return scores

# ============= 主流程 =============
def run_one_dataset(dataset, device="cuda"):
    print("="*60)
    print(f"SOTA 零样本对比 | dataset={dataset} | device={device}")
    print("="*60)

    df = load_dataset(dataset)
    _, _, df_test = split_by_ref(df, seed=42, n_val=8, n_test=16)
    test_paths = df_test["dist_path"].tolist()
    test_mos   = df_test["dmos" if "dmos" in df_test.columns else "mos"].values.astype(np.float64)
    print(f"数据集: {len(df)} 张, 测试 {len(df_test)} 张; 参考图 测试 {df_test['ref_id'].nunique()}")
    sys.stdout.flush()

    # 模型清单
    models = [
        "brisque", "niqe", "hyperiqa", "paq2piq", "musiq", "maniqa", "musiq-ava", 
        "topiq_nr", "clipiqa", "clipiqa+", "clipiqa+_rn50_512", "dbcnn"
    ]

    rows = []
    t_all = time.time()
    out_path = CSV_DIR / f"sota_zeroshot_{dataset}.csv"
    
    # ================= 1. 读取历史进度 =================
    finished_models = set()
    if out_path.exists():
        print(f"\n发现历史进度文件: {out_path}，正在读取...")
        try:
            df_old = pd.read_csv(out_path)
            finished_models = set(df_old["model"].dropna().unique())
            # 把历史结果转成 tuple 重新加入 rows，保证最后排序不丢
            for _, r in df_old.iterrows():
                rows.append((r["model"], r["srcc"], r["plcc"], r["krcc"], r["rmse"], r["status"]))
            print(f"已跳过已跑完的模型: {finished_models}")
        except Exception as e:
            print(f"读取历史进度失败: {e}")
    # ===================================================

    for mname in models:
        # ================= 2. 跳过已跑过的 =================
        if mname in finished_models:
            print(f"\n[{mname}] 已存在记录，跳过 (skip)")
            continue
        # ===================================================
        
        try:
            print(f"\n[{mname}] 零样本推理中 ...")
            sys.stdout.flush()
            pred = predict_zeroshot(mname, test_paths, device=device, bs=8)
            if pred is None or len(pred) != len(test_mos):
                print(f"  [{mname}] 输出长度异常或为空, 跳过")
                rows.append((mname, np.nan, np.nan, np.nan, np.nan, "fail"))
            else:
                srcc, plcc, krcc, rmse = metrics(test_mos, pred)
                print(f"  [{mname}] SRCC={srcc:.4f}  PLCC={plcc:.4f}  KRCC={krcc:.4f}  RMSE={rmse:.4f}")
                rows.append((mname, srcc, plcc, krcc, rmse, "ok"))
        except Exception as e:
            import traceback
            print(f"  [{mname}] 失败: {e}")
            traceback.print_exc()
            rows.append((mname, np.nan, np.nan, np.nan, np.nan, f"err:{type(e).__name__}"))
            
        # ================= 3. 跑完一个立刻存盘 =================
        temp_df = pd.DataFrame(rows, columns=["model", "srcc", "plcc", "krcc", "rmse", "status"])
        # 去重，防止重复写入同一个模型
        temp_df = temp_df.drop_duplicates(subset=["model"], keep="last")
        temp_df.to_csv(out_path, index=False)
        print(f"  [实时保存] 当前进度已写入 {out_path}")
        # =======================================================
        
        sys.stdout.flush()

    # ================= 4. 补齐我们自己的方法并生成最终汇总 =================
    main_csv = CSV_DIR / "main_ablation_kadid.csv"
    gen_csv  = CSV_DIR / "gen_ablation_kadid.csv"
    def _get_srcc(csv_path, cond_name):
        try:
            if not csv_path.exists(): return None
            df_m = pd.read_csv(csv_path)
            cond_col = "cond" if "cond" in df_m.columns else ("config" if "config" in df_m.columns else None)
            srcc_col = "srcc_mean" if "srcc_mean" in df_m.columns else ("srcc" if "srcc" in df_m.columns else None)
            if cond_col is None or srcc_col is None: return None
            row = df_m[df_m[cond_col] == cond_name]
            return float(row[srcc_col].iloc[0]) if len(row) > 0 else None
        except Exception:
            return None

    # 检查是否已经写入过 ours 的数据，避免重复追加
    if "GenAug-CLIP (baseline, ours)" not in finished_models:
        bl_srcc = _get_srcc(main_csv, "baseline")
        if bl_srcc is not None:
            rows.append(("GenAug-CLIP (baseline, ours)", bl_srcc, np.nan, np.nan, np.nan, "ours"))
        cw_srcc = _get_srcc(main_csv, "classical_w03")
        if cw_srcc is not None:
            rows.append(("GenAug-CLIP (classical+w03, ours)", cw_srcc, np.nan, np.nan, np.nan, "ours"))
        gw_srcc = _get_srcc(gen_csv, "gen_w03")
        if gw_srcc is not None:
            rows.append(("GenAug-CLIP (gen+w03, ours)", gw_srcc, np.nan, np.nan, np.nan, "ours"))

    # 最终汇总输出
    out = pd.DataFrame(rows, columns=["model","srcc","plcc","krcc","rmse","status"])
    out = out.drop_duplicates(subset=["model"], keep="last")
    out = out.sort_values("srcc", ascending=False, na_position="last").reset_index(drop=True)

    print("\n" + "="*60)
    print("SOTA 零样本对比汇总（KADID-10k, 同测试集）")
    print("="*60)
    print(out.to_string(index=False))
    out.to_csv(out_path, index=False)
    print(f"\n最终结果已写入: {out_path}")
    print(f"总用时: {time.time()-t_all:.1f}s")
    return out

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="kadid", choices=["kadid"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    run_one_dataset(args.dataset, args.device)

if __name__ == "__main__":
    main()