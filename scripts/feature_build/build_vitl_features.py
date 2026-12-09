import os, time, argparse
import numpy as np
import torch
from PIL import Image
import open_clip

ROOT = '/mnt/workspace/genaug'
WEIGHT = os.path.join(ROOT, 'clip_weights/vit_l14/pytorch_model.bin')
CACHE = os.path.join(ROOT, 'feature_cache')
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def load_model():
    model, _, preprocess = open_clip.create_model_and_transforms('ViT-L-14', pretrained=None, device='cpu')
    sd = torch.load(WEIGHT, map_location='cpu', weights_only=False)
    if isinstance(sd, dict) and 'state_dict' in sd:
        sd = sd['state_dict']
    sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
    mkeys = set(model.state_dict().keys())
    miss0 = len(mkeys - set(sd.keys()))
    print('[ViT-L] direct missing=%d unexpected=%d' % (miss0, len(set(sd.keys())-mkeys)), flush=True)
    if miss0 > len(mkeys)*0.3:
        mapped = {}
        for k, v in sd.items():
            nk = k
            if k.startswith('visual.') and not k.startswith('visual.trunk.'):
                rest = k[len('visual.'):]
                if rest.startswith('ln_post') or rest.startswith('proj'):
                    nk = 'visual.' + rest
                else:
                    nk = 'visual.trunk.' + rest
            mapped[nk] = v
        sd = mapped
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print('[ViT-L] loaded missing=%d unexpected=%d params=%d' %
          (len(missing), len(unexpected), sum(p.numel() for p in model.parameters())), flush=True)
    if len(missing) > len(mkeys)*0.3:
        raise RuntimeError('Too many missing keys, checkpoint incompatible: %s' % list(missing)[:10])
    model = model.to(DEVICE).eval()
    return model, preprocess


def extract(model, preprocess, paths, batch=64):
    out = []
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(paths), batch):
            imgs = []
            for p in paths[i:i+batch]:
                try:
                    imgs.append(preprocess(Image.open(p).convert('RGB')))
                except Exception:
                    imgs.append(torch.zeros(3, 224, 224))
            x = torch.stack(imgs).to(DEVICE)
            f = model.encode_image(x)
            f = f / f.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            out.append(f.cpu().numpy().astype(np.float32))
            if (i//batch) % 20 == 0:
                print('  extract %d/%d (%.0fs)' % (min(i+batch,len(paths)), len(paths), time.time()-t0), flush=True)
    return np.concatenate(out, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', nargs='+', default=['kadid','live','aug'])
    args = ap.parse_args()
    model, preprocess = load_model()
    specs = {
        'kadid': ('kadid_feat_v4.npz', 'kadid_feat_vitl14.npz'),
        'live': ('live_feat_v4.npz', 'live_feat_vitl14.npz'),
        'aug': ('augpool_gen_v1.npz', 'augpool_gen_vitl14.npz'),
    }
    for name in args.only:
        src_name, dst_name = specs[name]
        src = np.load(os.path.join(CACHE, src_name), allow_pickle=True)
        paths = src['paths']
        print('[%s] %d images' % (name, len(paths)), flush=True)
        feats = extract(model, preprocess, paths)
        dst = {}
        for k in src.files:
            dst[k] = src[k]
        dst['feats'] = feats
        out = os.path.join(CACHE, dst_name)
        np.savez_compressed(out, **dst)
        print('[%s] saved %s shape=%s' % (name, out, feats.shape), flush=True)
        del feats
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
