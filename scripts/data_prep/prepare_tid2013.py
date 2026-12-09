"""Prepare TID2013 feature caches with ViT-B/32 and ViT-L/14."""
import os
import re
import time
import argparse
import numpy as np
from PIL import Image

ROOT = '/mnt/workspace/genaug'
DATA = os.path.join(ROOT, 'datasets', 'tid2013')
CACHE = os.path.join(ROOT, 'feature_cache')

TYPE_MAP = {
    1: 'noise', 2: 'noise', 3: 'noise', 4: 'noise', 5: 'noise', 6: 'noise', 7: 'noise',
    8: 'blur', 9: 'blur',
    10: 'jpeg', 11: 'jpeg', 12: 'jpeg', 13: 'jpeg',
    14: 'noise', 15: 'noise', 16: 'contrast', 17: 'contrast', 18: 'contrast',
    19: 'noise', 20: 'noise', 21: 'noise', 22: 'color', 23: 'color', 24: 'other',
}


def find_file(root, basename):
    target = basename.lower()
    for dirpath, _, files in os.walk(root):
        for fn in files:
            if fn.lower() == target:
                return os.path.join(dirpath, fn)
    return None


def build_index(root):
    """Case-insensitive basename -> path index (handles I01_01_1.bmp / i01_01_1.BMP)."""
    idx = {}
    for dirpath, _, files in os.walk(root):
        for fn in files:
            if fn.lower().endswith(('.bmp', '.png', '.jpg', '.jpeg')):
                idx.setdefault(fn.lower(), os.path.join(dirpath, fn))
    return idx


def load_records():
    # TID2013: mos.txt has scores only; mos_with_names.txt has "MOS <filename>".
    meta = None
    for dirpath, _, files in os.walk(DATA):
        for fn in files:
            if fn.lower() == 'mos_with_names.txt':
                meta = os.path.join(dirpath, fn)
                break
        if meta:
            break
    if not meta:
        # fallback: any mos*.txt whose first line contains a filename
        for dirpath, _, files in os.walk(DATA):
            for fn in files:
                if fn.lower().startswith('mos') and fn.lower().endswith('.txt'):
                    meta = os.path.join(dirpath, fn)
                    break
            if meta:
                break
    if not meta:
        raise RuntimeError('No MOS txt found under %s' % DATA)
    idx = build_index(DATA)
    rec = []
    with open(meta, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            # Detect column order: "5.51 I01_01_1.bmp" (TID2013) vs "I01_01_1.bmp 5.51".
            a, b = parts[0], parts[1]
            name, val = (a, b) if a.lower().endswith(('.bmp', '.png', '.jpg', '.jpeg')) else (b, a)
            if not name.lower().endswith(('.bmp', '.png', '.jpg', '.jpeg')):
                continue
            try:
                mos = float(val)
            except ValueError:
                continue
            path = idx.get(os.path.basename(name).lower())
            if path is None or not os.path.exists(path):
                continue
            stem = os.path.splitext(os.path.basename(path))[0]
            bits = stem.split('_')
            ref = bits[0].upper()
            try:
                did = int(bits[1])
            except Exception:
                did = 0
            rec.append((path, mos, ref, TYPE_MAP.get(did, 'other'), did))
    if not rec:
        raise RuntimeError('Parsed 0 records from %s (check MOS format / image paths)' % meta)
    mos = np.asarray([x[1] for x in rec], np.float32)
    scores = 1.0 + 4.0 * (mos - mos.min()) / max(mos.max() - mos.min(), 1e-6)
    print('[tid2013] meta=%s images=%d refs=%d MOS=[%.3f,%.3f]' %
          (meta, len(rec), len(set(x[2] for x in rec)), mos.min(), mos.max()), flush=True)
    return rec, scores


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
            if (i // batch) % 20 == 0:
                print('  b32 %d/%d' % (min(i+batch, len(paths)), len(paths)), flush=True)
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
            # transformers >=5 returns BaseModelOutputWithPooling; older returns Tensor
            if hasattr(f, 'pooler_output'):
                f = f.pooler_output
            elif isinstance(f, tuple):
                f = f[0]
            f = f / f.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            out.append(f.cpu().numpy().astype(np.float32))
            if (i // batch) % 20 == 0:
                print('  vitl %d/%d' % (min(i+batch, len(paths)), len(paths)), flush=True)
    return np.concatenate(out, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--force', action='store_true', help='recompute b32 even if cache exists')
    args = ap.parse_args()
    t0 = time.time()
    rec, scores = load_records()
    paths = np.asarray([x[0] for x in rec], dtype=object)
    refs = np.asarray([x[2] for x in rec], dtype=object)
    dtypes = np.asarray([x[3] for x in rec], dtype=object)
    dids = np.asarray([x[4] for x in rec], np.int64)

    b32_cache = os.path.join(CACHE, 'tid2013_feat_v4.npz')
    if os.path.exists(b32_cache) and not args.force:
        d = np.load(b32_cache, allow_pickle=True)
        f32 = d['feats']
        print('[b32] reuse cache %s' % (f32.shape,), flush=True)
    else:
        m, p, dev = load_b32()
        f32 = extract_b32(m, p, dev, paths.tolist(), args.batch)
        print('[b32] %s (%.0fs)' % (f32.shape, time.time()-t0), flush=True)

    m2, p2, dev2 = load_vitl()
    fl = extract_vitl(m2, p2, dev2, paths.tolist(), args.batch)
    print('[vitl] %s unique=%d (%.0fs)' %
          (fl.shape, len(np.unique(fl.reshape(fl.shape[0], -1), axis=0)), time.time()-t0), flush=True)

    base = dict(paths=paths, feats=f32, scores=scores, refs=refs,
                dist_type=dtypes, distort_id=dids)
    np.savez_compressed(os.path.join(CACHE, 'tid2013_feat_v4.npz'), **base)
    base2 = dict(base)
    base2['feats'] = fl
    np.savez_compressed(os.path.join(CACHE, 'tid2013_feat_vitl14.npz'), **base2)
    print('[done] saved TID2013 caches (%.0fs)' % (time.time()-t0), flush=True)


if __name__ == '__main__':
    main()
