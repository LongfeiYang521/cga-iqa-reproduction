"""Build a real-image augmentation pool with valid paths and dual CLIP features.

The previous generative pool stored virtual paths (__gen__/...), which made ViT-L
features collapse to a single black-image vector. This script creates actual
distorted images from KADID reference-like samples and caches features for both
ViT-B/32 and ViT-L/14.
"""
import os
import time
import argparse
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance

ROOT = '/mnt/workspace/genaug'
CACHE = os.path.join(ROOT, 'feature_cache')
SRC = os.path.join(CACHE, 'kadid_feat_v4.npz')
OUT_DIR = os.path.join(ROOT, 'datasets', 'aug_real_v1')
OUT_NPZ = os.path.join(CACHE, 'augpool_real_v1.npz')
TYPES = ['blur', 'jpeg', 'noise', 'lowlight', 'fograin']
LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5]
DROP = {'blur': 0.8, 'jpeg': 0.6, 'noise': 1.2, 'lowlight': 1.0, 'fograin': 1.0}


def make_aug(img, typ, level, rng):
    if typ == 'blur':
        return img.filter(ImageFilter.GaussianBlur(radius=1.0 + 14.0 * level))
    if typ == 'jpeg':
        import io
        q = int(95 - 75 * level)
        buf = io.BytesIO()
        img.save(buf, format='JPEG', quality=q)
        buf.seek(0)
        return Image.open(buf).convert('RGB')
    arr = np.asarray(img).astype(np.float32) / 255.0
    if typ == 'noise':
        sigma = 0.02 + 0.22 * level
        arr = arr + rng.normal(0, sigma, arr.shape).astype(np.float32)
    elif typ == 'lowlight':
        gamma = 1.0 + 3.0 * level
        arr = np.clip(arr, 1e-4, 1.0) ** gamma
    elif typ == 'fograin':
        fog = 0.15 + 0.5 * level
        arr = arr * (1.0 - fog) + fog * 0.75
        arr = arr + rng.normal(0, 0.03 + 0.08 * level, arr.shape).astype(np.float32)
    else:
        raise ValueError(typ)
    return Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))


def build_images(limit_refs=None):
    os.makedirs(OUT_DIR, exist_ok=True)
    d = np.load(SRC, allow_pickle=True)
    paths = [str(p) for p in d['paths']]
    scores = np.asarray(d['scores'], np.float32)
    refs = np.asarray(d['refs']).astype(str)
    # One cleanest image per reference (highest MOS) as the augmentation source.
    best = {}
    for i, r in enumerate(refs):
        if r not in best or scores[i] > best[r][1]:
            best[r] = (paths[i], float(scores[i]))
    keys = sorted(best.keys(), key=lambda x: int(float(x)))
    if limit_refs is not None:
        keys = keys[:int(limit_refs)]
    rng = np.random.RandomState(20261128)
    records = []
    for r in keys:
        base_path, base_score = best[r]
        img = Image.open(base_path).convert('RGB')
        for typ in TYPES:
            for lev in LEVELS:
                out_name = 'ref%s_%s_%.1f.png' % (r, typ, lev)
                out_path = os.path.join(OUT_DIR, out_name)
                aug = make_aug(img, typ, lev, rng)
                aug.save(out_path)
                pseudo = base_score - DROP[typ] * (lev / max(LEVELS))
                pseudo = float(np.clip(pseudo, 1.0, 5.0))
                records.append((out_path, pseudo, r, typ, lev))
    print('[build] refs=%d images=%d out=%s' % (len(keys), len(records), OUT_DIR), flush=True)
    return records


def load_b32():
    import torch
    import open_clip
    w = os.path.join(ROOT, 'clip_weights/open_clip_pytorch_model.bin')
    model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained=None, device='cpu')
    sd = torch.load(w, map_location='cpu', weights_only=False)
    if isinstance(sd, dict) and 'state_dict' in sd:
        sd = sd['state_dict']
    sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print('[b32] missing=%d unexpected=%d' % (len(missing), len(unexpected)), flush=True)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    return model.to(dev).eval(), preprocess, dev


def extract_b32(model, preprocess, dev, paths, batch=64):
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(paths), batch):
            imgs = [preprocess(Image.open(p).convert('RGB')) for p in paths[i:i+batch]]
            f = model.encode_image(torch.stack(imgs).to(dev))
            f = f / f.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            out.append(f.cpu().numpy().astype(np.float32))
    return np.concatenate(out, 0)


def load_vitl():
    import torch
    from transformers import CLIPModel, CLIPImageProcessor
    wdir = os.path.join(ROOT, 'clip_weights/vit_l14')
    model = CLIPModel.from_pretrained(wdir)
    proc = CLIPImageProcessor.from_pretrained(wdir)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('[vitl] loaded params=%d dev=%s' % (sum(p.numel() for p in model.parameters()), dev), flush=True)
    return model.to(dev).eval(), proc, dev


def extract_vitl(model, proc, dev, paths, batch=64):
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(paths), batch):
            imgs = [Image.open(p).convert('RGB') for p in paths[i:i+batch]]
            x = proc(images=imgs, return_tensors='pt').pixel_values.to(dev)
            f = model.get_image_features(pixel_values=x)
            f = f / f.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            out.append(f.cpu().numpy().astype(np.float32))
    return np.concatenate(out, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit-refs', type=int, default=None)
    ap.add_argument('--batch', type=int, default=64)
    args = ap.parse_args()
    t0 = time.time()
    rec = build_images(args.limit_refs)
    paths = [x[0] for x in rec]
    dmos = np.asarray([x[1] for x in rec], np.float32)
    refs = np.asarray([x[2] for x in rec], dtype=object)
    dtypes = np.asarray([x[3] for x in rec], dtype=object)
    strength = np.asarray([x[4] for x in rec], np.float32)

    m, p, dev = load_b32()
    f32 = extract_b32(m, p, dev, paths, args.batch)
    print('[b32] feats=%s (%.0fs)' % (f32.shape, time.time()-t0), flush=True)

    m2, p2, dev2 = load_vitl()
    fl = extract_vitl(m2, p2, dev2, paths, args.batch)
    print('[vitl] feats=%s unique=%d (%.0fs)' %
          (fl.shape, len(np.unique(fl.reshape(fl.shape[0], -1), axis=0)), time.time()-t0), flush=True)

    np.savez_compressed(OUT_NPZ,
                        feats=f32, feats_b32=f32, feats_vitl14=fl,
                        paths=np.asarray(paths, dtype=object), dmos=dmos,
                        refs=refs, dist_type=dtypes, strength=strength)
    print('[done] saved %s (%.0fs)' % (OUT_NPZ, time.time()-t0), flush=True)


if __name__ == '__main__':
    main()
