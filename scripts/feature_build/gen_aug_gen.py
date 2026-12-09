#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GenAug-CLIP-IQA 生成式增强池构建（v2: 鲁棒 ref_img 解析 + 参考图目录自动探测 + CSV 诊断）
=========================================================================================
方案：
  - 基于 KADID-10k 的 57 张训练参考图，用 SD v1.5 的 img2img 生成"感知上真实的失真图"
  - 5 类退化族：blur / noise / jpeg / lowlight / fograin
  - 每类 4 个强度（strength=0.15/0.30/0.50/0.75，控制 img2img 重绘程度）
  - 每张参考图生成 5x4=20 张增强图，总计 57x20=1140 张
  - 离线提取 CLIP ViT-B/32 特征并缓存到 feature_cache/augpool_gen_v1.npz
  - 伪标签：参考图在 KADID 训练集内 dmos 均值 mu_ref，按强度做单调递减插值，clip 到 [1, 5]

与 v1 的区别（v1 因假设 ref_img 是字符串路径而崩溃）：
  - ref_img 列兼容 int / numpy 整数 / "I01" / "I01.png" / "refimgs/I01.jpg" 多种写法
  - 参考图目录不再写死，自动在 datasets/kadid/ 下探测含 I01.png 的目录
  - 启动时先打印 CSV 诊断信息（列名、dtype、样本值、参考图数量、路径解析测试），
    若关键信息异常会明确提示，避免"盲跑后崩"

模型来源：
  - 魔搭（ModelScope）国内源：AI-ModelScope/stable-diffusion-v1-5
  - 自动离线缓存到 sd_weights/，后续运行不再下载

输出缓存键（与 run_experiments_v4.py 的 load_gen_pool 严格对齐）：
  feats(FP16 NxD) / paths / dmos(FP32) / ref_img / dist_type / strength

用法：
  cd /mnt/workspace/genaug
  nohup python -u gen_aug_gen.py --num_inference_steps 20 --save_samples 40 > gen_v2.log 2>&1 &
"""
import os
import re
import sys
import time
import argparse
import random

import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image

import torch
import torch.nn.functional as F

# ---------- 路径 ----------
ROOT = Path("/mnt/workspace/genaug")
KADID_DIR = ROOT / "datasets/kadid"
KADID_CSV = KADID_DIR / "dmos.csv"
CACHE_DIR = ROOT / "feature_cache"
CACHE_DIR.mkdir(exist_ok=True)
SD_CACHE = ROOT / "sd_weights"
SD_CACHE.mkdir(exist_ok=True)
GEN_CACHE = CACHE_DIR / "augpool_gen_v1.npz"
SAMPLE_DIR = ROOT / "temp_aug" / "gen_samples"
SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 训练参考图划分：ref_id <= 57 为训练（与 run_experiments_v4.py 保持一致）
N_TRAIN_REFS = 57

# ---------- 退化族定义 ----------
DEG_FAMILIES = {
    "blur": {
        "prompts": [
            "a slightly out-of-focus photograph, soft lens blur, mild motion blur",
            "a blurry photograph, heavy motion blur, defocused",
        ],
        "strengths": [0.15, 0.30, 0.50, 0.75],
        "dmos_slope": -1.8,
    },
    "noise": {
        "prompts": [
            "a noisy photograph, visible film grain, ISO noise",
            "a heavily noisy grainy photo, strong digital noise, color noise",
        ],
        "strengths": [0.15, 0.30, 0.50, 0.75],
        "dmos_slope": -2.0,
    },
    "jpeg": {
        "prompts": [
            "a heavily compressed JPEG image, visible blocky compression artifacts",
            "a low-bitrate compressed picture, JPEG blocking, ringing artifacts",
        ],
        "strengths": [0.15, 0.30, 0.50, 0.75],
        "dmos_slope": -1.6,
    },
    "lowlight": {
        "prompts": [
            "a dark underexposed photograph, low lighting, dim scene",
            "a very dark photo, noisy low-light image, shadows dominate",
        ],
        "strengths": [0.15, 0.30, 0.50, 0.75],
        "dmos_slope": -1.7,
    },
    "fograin": {
        "prompts": [
            "a foggy hazy photograph, atmospheric haze, soft fog",
            "a photo in heavy rain, rain streaks, wet, low visibility",
        ],
        "strengths": [0.15, 0.30, 0.50, 0.75],
        "dmos_slope": -1.9,
    },
}


# ============================== CSV / 参考图解析 ============================== #
def ref_id_of(value):
    """把 ref_img 列的值统一解析成整数 ref_id。

    兼容：int / numpy 整数 / "I01" / "I01.png" / "refimgs/I01.jpg" / "1"
    解析失败返回 -1。
    """
    try:
        if isinstance(value, (int, np.integer)):
            return int(value)
        if isinstance(value, (float, np.floating)) and float(value).is_integer():
            return int(value)
        stem = Path(str(value).strip()).stem       # 去掉目录与扩展名
        # 优先取开头编号：I01 / I1 / 01 / 1 ；避免把 I1_01_01 误解析成 10101
        m = re.match(r"^[Ii]?(\d+)", stem)
        if m:
            return int(m.group(1))
        digits = "".join(ch for ch in stem if ch.isdigit())
        return int(digits) if digits else -1
    except Exception:
        return -1


def find_ref_dir(base_dir):
    """在 datasets/kadid 下自动探测参考图所在目录（含 I01.png/I01.bmp 等）。"""
    if not base_dir.exists():
        return None
    candidates = []
    for name in ["reference_images", "refimgs", "ref", "images", "distorted_images"]:
        candidates.append(base_dir / name)
    for p in sorted(base_dir.iterdir()):
        if p.is_dir() and p not in candidates:
            candidates.append(p)
    probe_names = ["I01.png", "I01.bmp", "I01.jpg", "I01.jpeg", "1.png", "I1.png"]
    for d in candidates:
        if not d.exists():
            continue
        for fn in probe_names:
            if (d / fn).exists():
                return d
    return None


def ref_path_for(ref_id, ref_dir):
    """按常见命名规则定位某张参考图的真实文件路径。"""
    for fmt in ["I{:02d}.png", "I{:02d}.bmp", "I{:02d}.jpg", "I{:02d}.jpeg",
                "{:02d}.png", "{:02d}.bmp", "I{}.png", "{}.png"]:
        p = ref_dir / fmt.format(ref_id)
        if p.exists():
            return p
    return None


def diagnose_and_extract_refs():
    """读取 dmos.csv，打印诊断信息，返回 (ref_ids, mu_by_ref_id, ref_dir)。"""
    if not KADID_CSV.exists():
        print(f"[错误] 找不到标注文件 {KADID_CSV}")
        sys.exit(1)

    df = pd.read_csv(KADID_CSV)
    print("[CSV诊断] 列名:", list(df.columns))
    if "ref_img" not in df.columns or "dmos" not in df.columns:
        print("[错误] dmos.csv 缺少 ref_img 或 dmos 列，请先跑 prepare_kadid.py")
        sys.exit(1)

    print(f"[CSV诊断] ref_img 列: dtype={df['ref_img'].dtype}, 样本值={df['ref_img'].head(5).tolist()}")
    print(f"[CSV诊断] dmos    列: dtype={df['dmos'].dtype}, 样本值={df['dmos'].head(5).tolist()}, "
          f"范围=[{df['dmos'].min():.3f}, {df['dmos'].max():.3f}]")

    df["ref_id"] = df["ref_img"].apply(ref_id_of)
    n_bad = int((df["ref_id"] < 0).sum())
    if n_bad > 0:
        print(f"[警告] 有 {n_bad} 行 ref_img 无法解析出编号，将被忽略")

    df_tr = df[(df["ref_id"] >= 1) & (df["ref_id"] <= N_TRAIN_REFS)].copy()
    ref_ids = sorted(df_tr["ref_id"].unique().tolist())
    mu_by_ref_id = df_tr.groupby("ref_id")["dmos"].mean().to_dict()
    print(f"[参考图] 训练参考图(ref_id<=%d)：{len(ref_ids)} 张  编号={ref_ids[:8]}{'...' if len(ref_ids) > 8 else ''}")

    ref_dir = find_ref_dir(KADID_DIR)
    if ref_dir is None:
        print("[错误] 在 datasets/kadid/ 下未找到任何参考图目录（含 I01.png/I01.bmp 等）")
        print("       请执行: ls -R /mnt/workspace/genaug/datasets/kadid | head -40")
        sys.exit(1)
    print(f"[参考图] 参考图目录: {ref_dir}")

    # 路径解析自检
    ok_cnt = 0
    for rid in ref_ids[:3]:
        p = ref_path_for(rid, ref_dir)
        print(f"[参考图] 解析测试 ref_id={rid} -> {p}  存在={p is not None}")
        ok_cnt += int(p is not None)
    if ok_cnt == 0:
        print("[错误] 参考图命名规则无法匹配，请把上面目录里的文件名截图给我")
        print("       可用文件名示例:", [x.name for x in sorted(ref_dir.iterdir())[:8]])
        sys.exit(1)

    # 统计真正可用的参考图
    usable = [rid for rid in ref_ids if ref_path_for(rid, ref_dir) is not None]
    print(f"[参考图] 可定位到文件的参考图: {len(usable)}/{len(ref_ids)} 张")
    if len(usable) == 0:
        sys.exit(1)
    return usable, mu_by_ref_id, ref_dir


# ============================== 模型加载 ============================== #
def load_sd_pipeline():
    """优先从魔搭国内源加载 Stable Diffusion v1.5 img2img pipeline（fp16）。"""
    print("[SD] 加载 Stable Diffusion v1.5 (img2img, fp16)...")
    from diffusers import StableDiffusionImg2ImgPipeline, DDIMScheduler

    candidates = [
        ("modelscope", "AI-ModelScope/stable-diffusion-v1-5"),
        ("hf",         "stable-diffusion-v1-5/stable-diffusion-v1-5"),
        ("hf",         "runwayml/stable-diffusion-v1-5"),
    ]
    pipe = None
    for src, mid in candidates:
        try:
            if src == "modelscope":
                from modelscope import snapshot_download
                local_dir = str(SD_CACHE / "sd-v1-5")
                if not (Path(local_dir) / "model_index.json").exists():
                    print(f"[SD]   从 ModelScope 下载 {mid} ...")
                    snapshot_download(mid, cache_dir=str(SD_CACHE / "ms_cache"),
                                      local_dir=local_dir)
                model_id = local_dir
            else:
                os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
                model_id = mid
            pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
                model_id, torch_dtype=torch.float16, safety_checker=None
            )
            print(f"[SD]   成功加载：{src}::{mid}")
            break
        except Exception as e:
            print(f"[SD]   {src}::{mid} 加载失败: {e}")
            continue
    if pipe is None:
        raise RuntimeError("所有 SD 模型源均加载失败，请检查网络")

    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to(DEVICE)
    pipe.enable_attention_slicing()
    try:
        pipe.enable_xformers_memory_efficient_attention()
    except Exception:
        pass
    return pipe


def load_clip():
    """加载与实验相同的 open_clip ViT-B/32（复用本地权重）。"""
    print("[CLIP] 加载 open_clip ViT-B/32 ...")
    import open_clip
    w = ROOT / "clip_weights/open_clip_pytorch_model.bin"
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained=str(w))
    model = model.to(DEVICE).eval()
    return model, preprocess


@torch.no_grad()
def feat_from_pil(model, preprocess, pil_img):
    x = preprocess(pil_img).unsqueeze(0).to(DEVICE)
    f = model.encode_image(x)
    f = F.normalize(f, dim=-1)
    return f[0].cpu().float().numpy().astype(np.float16)


# ============================== 主流程 ============================== #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num_inference_steps", type=int, default=20, help="DDIM 步数")
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--guidance_scale", type=float, default=7.5)
    ap.add_argument("--save_samples", type=int, default=40, help="保存前 N 张样例图")
    ap.add_argument("--force", action="store_true", help="忽略已有缓存，强制重建")
    args = ap.parse_args()

    if GEN_CACHE.exists() and not args.force:
        d = np.load(GEN_CACHE, allow_pickle=True)
        print(f"[缓存] 已存在 {GEN_CACHE}：{len(d['feats'])} 张，直接复用")
        print(f"       keys = {list(d.keys())}")
        return

    # 1) 解析参考图（含 CSV 诊断）
    ref_ids, mu_by_ref_id, ref_dir = diagnose_and_extract_refs()

    # 2) 加载模型
    clip_model, preprocess = load_clip()
    sd_pipe = load_sd_pipeline()
    g = torch.Generator(device="cpu")
    rng = random.Random(args.seed)

    feats_all, paths_all, scores_all, refs_all, types_all, strengths_all = [], [], [], [], [], []
    t0 = time.time()
    saved = 0
    n_strength = sum(len(f["strengths"]) for f in DEG_FAMILIES.values())
    total_plan = len(ref_ids) * n_strength
    print(f"[计划] {len(ref_ids)} refs x {len(DEG_FAMILIES)} families x 4 strengths = {total_plan} 张生成式增强样本")

    for ri, rid in enumerate(ref_ids):
        ref_path = ref_path_for(rid, ref_dir)
        try:
            init_img = Image.open(ref_path).convert("RGB").resize((512, 512), Image.LANCZOS)
        except Exception as e:
            print(f"[跳过] 参考图 {ref_path} 打开失败: {e}")
            continue
        mu = float(mu_by_ref_id[rid])

        for fam_name, fam in DEG_FAMILIES.items():
            for s in fam["strengths"]:
                prompt = rng.choice(fam["prompts"])
                g.manual_seed(args.seed + saved)
                try:
                    out = sd_pipe(
                        prompt=prompt,
                        image=init_img,
                        strength=s,
                        num_inference_steps=args.num_inference_steps,
                        guidance_scale=args.guidance_scale,
                        generator=g,
                    )
                    gen_img = out.images[0]
                except Exception as e:
                    print(f"[跳过] ref={rid} {fam_name} s={s} 生成失败: {e}")
                    continue

                # 伪标签：mu + slope*(s-0.10)，clip 到 [1,5]（与真实 dmos 同一数值空间）
                dmos_pseudo = float(np.clip(mu + fam["dmos_slope"] * (s - 0.10), 1.0, 5.0))

                feat_224 = gen_img.resize((224, 224), Image.BILINEAR)
                feat = feat_from_pil(clip_model, preprocess, feat_224)

                feats_all.append(feat)
                paths_all.append(f"__gen__/{fam_name}_s{s:.2f}_I{rid:02d}.png")
                scores_all.append(dmos_pseudo)
                refs_all.append(rid)
                types_all.append(fam_name)
                strengths_all.append(s)

                if saved < args.save_samples:
                    sp = SAMPLE_DIR / f"{ri:02d}_{fam_name}_s{int(s*100):02d}.png"
                    gen_img.save(sp)

                saved += 1
                if saved % 50 == 0:
                    el = time.time() - t0
                    eta = el / saved * (total_plan - saved)
                    print(f"[进度] {saved}/{total_plan}  用时 {el/60:.1f}min  剩余 {eta/60:.1f}min")

    if saved == 0:
        print("[错误] 未生成任何样本，请检查上面的报错")
        sys.exit(1)

    feats_arr = np.stack(feats_all, axis=0)
    scores_arr = np.array(scores_all, dtype=np.float32)
    types_arr = np.array(types_all)
    strengths_arr = np.array(strengths_all, dtype=np.float32)
    np.savez_compressed(
        GEN_CACHE,
        feats=feats_arr,
        paths=np.array(paths_all),
        dmos=scores_arr,
        ref_img=np.array(refs_all),
        dist_type=types_arr,
        strength=strengths_arr,
    )
    el = time.time() - t0
    print(f"[完成] 共生成并缓存 {saved} 张，耗时 {el/60:.1f}min")
    print(f"[缓存] -> {GEN_CACHE}")
    print(f"[样例] 前 {args.save_samples} 张样例图 -> {SAMPLE_DIR}")
    print(f"[分数] 伪标签范围 [{scores_arr.min():.2f}, {scores_arr.max():.2f}] 均值 {scores_arr.mean():.2f}")
    for fam in DEG_FAMILIES:
        m = types_arr == fam
        if m.sum() > 0:
            print(f"       {fam:10s}: {int(m.sum())} 张, 伪标签均值 {scores_arr[m].mean():.2f}")


if __name__ == "__main__":
    main()
