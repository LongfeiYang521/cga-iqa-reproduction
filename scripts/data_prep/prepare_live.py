#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LIVE 数据集准备脚本（v4：982 张磁盘 bmp 与 dmos_realigned.mat 的 982 条一一对应）

== 关键事实（来自 diagnose_live.py 对本机 dmos_realigned.mat 的实测）==
- dmos_new 长度 = 982；orgs 长度 = 982（0/1，值 1 有 203 个，值 0 有 779 个）
- 磁盘 5 个失真目录共 982 张 bmp：
      jp2k 227 + jpeg 233 + wn 174 + gblur 174 + fastfading 174 = 982
- 磁盘总数(982) 与 mat 条数(982) 完全一致 → 按顺序一一对应，**不跳过任何条目**
  （旧版"跳过 orgs==1"是错的：orgs==1 的 203 条在磁盘上同样有对应 bmp）
- 每个失真目录内部，bmp 文件名按数字升序（img1 < img2 < ... < img10 < ... < img227）
- mat 的 5 个块与 5 个目录顺序一致：jp2k→jpeg→wn→gblur→fastfading
- 因此映射规则：把 5 个目录按此顺序首尾相接，块内按数字升序，逐条对应 mat 的 982 条

== 输出 ==
datasets/live/dmos.csv
  列：dist_img, ref_img, dmos, dmos_std, dist_type
  dist_img 用相对路径（如 jp2k/img1.bmp），供 run_experiments_v4.py 精确匹配
  （LIVE 各目录都有 img1.bmp，必须用相对路径，不能只靠 basename）

== 说明 ==
本 mat 是精简版，无参考图映射字段（imgnames），故 ref_img 统一置为 "NA"。
跨数据集泛化实验只用 (dist_img, dmos)，ref_img 不参与计算，不影响结果。
"""
import os
import re
import glob
import numpy as np
import pandas as pd
from scipy.io import loadmat

ROOT = os.path.dirname(os.path.abspath(__file__))
LIVE_DIR = os.path.join(ROOT, "datasets", "live")
MAT_PATH = os.path.join(LIVE_DIR, "dmos_realigned.mat")
CSV_PATH = os.path.join(LIVE_DIR, "dmos.csv")

# LIVE Release 2 五类失真的标准顺序（与 mat 5 个块的顺序一致）
DIST_ORDER = ["jp2k", "jpeg", "wn", "gblur", "fastfading"]


def _natural_key(path):
    """按文件名中的数字升序：img1 < img2 < ... < img10 < ... < img100"""
    m = re.search(r"(\d+)", os.path.basename(path))
    return int(m.group(1)) if m else -1


def _find_dir(name):
    """大小写不敏感地定位失真目录。"""
    dp = os.path.join(LIVE_DIR, name)
    if os.path.isdir(dp):
        return dp
    if os.path.isdir(LIVE_DIR):
        for cand in os.listdir(LIVE_DIR):
            if cand.lower() == name.lower() and os.path.isdir(os.path.join(LIVE_DIR, cand)):
                return os.path.join(LIVE_DIR, cand)
    return None


def main():
    print("=" * 70)
    print("LIVE 数据集准备（v4：982 张 bmp 与 mat 982 条一一对应）")
    print("=" * 70)

    # ---------- 1. 读取 mat ----------
    print(f"[1/4] 加载 {MAT_PATH}")
    mat = loadmat(MAT_PATH)
    keys = sorted(k for k in mat.keys() if not k.startswith("_"))
    print(f"    mat 字段: {keys}")

    dmos_key = next((k for k in ["dmos_new", "dmos", "DMOS", "dmos_realigned"] if k in mat), None)
    assert dmos_key is not None, f"未找到 DMOS 字段，现有字段: {keys}"
    dmos_arr = mat[dmos_key].flatten().astype(np.float64)
    print(f"    DMOS 字段: {dmos_key}，长度 = {len(dmos_arr)}")

    if "dmos_std" in mat:
        std_arr = mat["dmos_std"].flatten().astype(np.float64)
    else:
        std_arr = np.zeros_like(dmos_arr)

    if "orgs" in mat:
        orgs_arr = mat["orgs"].flatten().astype(int)
        vals, cnts = np.unique(orgs_arr, return_counts=True)
        print(f"    orgs: 长度 = {len(orgs_arr)}，分布 = {dict(zip(vals.tolist(), cnts.tolist()))}")
    else:
        orgs_arr = np.zeros(len(dmos_arr), dtype=int)
        print("    [提示] 无 orgs 字段")

    # ---------- 2. 扫描磁盘失真图像 ----------
    print("[2/4] 扫描磁盘失真图像")
    blocks = []
    for d in DIST_ORDER:
        dp = _find_dir(d)
        assert dp is not None, f"未找到失真目录：{d}"
        files = sorted(glob.glob(os.path.join(dp, "*.bmp")), key=_natural_key)
        blocks.append((d, dp, files))
        print(f"    {d:12s}: {len(files):4d} 张 bmp")

    total_disk = sum(len(f) for _, _, f in blocks)
    print(f"    磁盘失真图总数: {total_disk}")
    assert total_disk == len(dmos_arr), (
        f"磁盘 {total_disk} 张与 mat {len(dmos_arr)} 条不一致，无法一一对应！\n"
        f"    请确认 datasets/live/ 下 5 个失真目录是否完整（标准为 982 张）。"
    )

    # ---------- 3. 逐块一一对应 ----------
    print("[3/4] 逐块一一对应（不跳过任何条目）")
    records = []
    offset = 0
    for d, dp, files in blocks:
        n = len(files)
        seg_orgs = orgs_arr[offset:offset + n]
        seg_dmos = dmos_arr[offset:offset + n]
        for i, fp in enumerate(files):
            gi = offset + i
            records.append({
                "dist_img": os.path.relpath(fp, LIVE_DIR).replace("\\", "/"),
                "ref_img": "NA",
                "dmos": float(dmos_arr[gi]),
                "dmos_std": float(std_arr[gi]),
                "dist_type": d,
            })
        print(f"    {d:12s}: 磁盘 {n:4d} 张 → mat[{offset},{offset + n})  "
              f"orgs==1={int((seg_orgs == 1).sum()):3d}  "
              f"dmos范围[{seg_dmos.min():.1f}, {seg_dmos.max():.1f}]")
        offset += n

    # ---------- 4. 校验并写 CSV ----------
    print("[4/4] 一致性校验并写 CSV")
    assert len(records) == len(dmos_arr), f"记录数 {len(records)} ≠ mat 条数 {len(dmos_arr)}"
    df = pd.DataFrame(records)[["dist_img", "ref_img", "dmos", "dmos_std", "dist_type"]]
    df.to_csv(CSV_PATH, index=False)
    print(f"    写入 {CSV_PATH}")
    print(f"    CSV 记录总数: {len(df)} （mat 条数 {len(dmos_arr)}）")
    print(f"    各类型数量: {df['dist_type'].value_counts().to_dict()}")
    print(f"    DMOS 范围: [{df['dmos'].min():.2f}, {df['dmos'].max():.2f}]")
    print("    前3行预览:")
    print(df.head(3).to_string(index=False))
    print(f"\nLIVE 数据集准备完成：{len(df)} 张失真图（与磁盘 {total_disk} 张完全一致）")


if __name__ == "__main__":
    main()
