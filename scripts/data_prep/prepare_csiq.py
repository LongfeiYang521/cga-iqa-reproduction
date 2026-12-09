import os, sys, argparse, time
import numpy as np
import pandas as pd
import torch
from PIL import Image
import open_clip

ROOT = '/mnt/workspace/genaug'
DATA = os.path.join(ROOT, 'datasets')
CACHE = os.path.join(ROOT, 'feature_cache')


def load_clip(kind, device):
    if kind == 'vit_l14':
        name = 'ViT-L-14'
        w = os.path.join(ROOT, 'clip_weights/vit_l14/pytorch_model.bin')
    else:
        name = 'ViT-B-32'
        w = os.path.join(ROOT, 'clip_weights/open_clip_pytorch_model.bin')
    model, _, preprocess = open_clip.create_model_and_transforms(name, pretrained=None, device='cpu')
    sd = torch.load(w, map_location='cpu', weights_only=False)
    if isinstance(sd, dict) and 'state_dict' in sd: sd = sd['state_dict']
    sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
    mkeys = set(model.state_dict().keys())
    if len(mkeys - set(sd.keys())) > len(mkeys)*0.3:
        mapped = {}
        for k, v in sd.items():
            nk = k
            if k.startswith('visual.') and not k.startswith('visual.trunk.'):
                rest = k[7:]
                nk = 'visual.'+rest if rest.startswith(('ln_post','proj')) else 'visual.trunk.'+rest
            mapped[nk] = v
        sd = mapped
    miss, unexp = model.load_state_dict(sd, strict=False)
    print('[%s] missing=%d unexpected=%d' % (kind, len(miss), len(unexp)), flush=True)
    return model.to(device).eval(), preprocess


def extract(model, preprocess, paths, device, batch=64):
    out = []
    with torch.no_grad():
        for i in range(0, len(paths), batch):
            imgs = []
            for p in paths[i:i+batch]:
                try: imgs.append(preprocess(Image.open(p).convert('RGB')))
                except Exception: imgs.append(torch.zeros(3,224,224))
            f = model.encode_image(torch.stack(imgs).to(device))
            f = f / f.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            out.append(f.cpu().numpy().astype(np.float32))
            if (i//batch) % 20 == 0: print('  %d/%d' % (min(i+batch,len(paths)), len(paths)), flush=True)
    return np.concatenate(out, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clip', default='vit_b32', choices=['vit_b32','vit_l14'])
    ap.add_argument('--suffix', default='v4')
    args = ap.parse_args()
    base = os.path.join(DATA, 'CSIQ')
    label = os.path.join(base, 'csiq_label.txt')
    if not os.path.exists(label):
        print('CSIQ not ready at', label); sys.exit(2)
    df = pd.read_csv(label, sep=r'\s+', header=None, names=['name','dmos'])
    df['path'] = df['name'].apply(lambda x: os.path.join(base,'dst_imgs',x))
    df = df[df.path.apply(os.path.exists)].reset_index(drop=True)
    df['ref'] = df['name'].apply(lambda x: x.split('.')[0])
    # DMOS (0~1, higher=worse) -> MOS-like score (1~5, higher=better)
    df['score'] = 1.0 + 4.0*(1.0-df['dmos'].astype(float))
    print('CSIQ', len(df), 'images', df.ref.nunique(), 'refs', flush=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, preprocess = load_clip(args.clip, device)
    feats = extract(model, preprocess, df.path.tolist(), device)
    out = os.path.join(CACHE, 'csiq_feat_%s.npz' % args.suffix)
    np.savez_compressed(out, paths=df.path.values, feats=feats,
                        scores=df.score.values.astype(np.float32), refs=df.ref.values)
    print('saved', out, feats.shape, flush=True)


if __name__ == '__main__': main()
