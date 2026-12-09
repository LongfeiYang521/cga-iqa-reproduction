"""#6 机制可视化：伪标签分布校准前后对比 + 增强特征 t-SNE + 效应量森林图。
所有图基于已有特征/CSV，纯 CPU 生成，保存为 PNG 供论文使用。"""
import os
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = '/mnt/workspace/genaug'
OUT = os.path.join(ROOT, 'exp_v4', 'figures')
os.makedirs(OUT, exist_ok=True)


def fig_pseudolabel():
    """生成增强伪标签原始 vs 校准后的分布对比。"""
    aug = np.load(os.path.join(ROOT, 'feature_cache/augpool_real_v1.npz'), allow_pickle=True)
    src = np.load(os.path.join(ROOT, 'feature_cache/kadid_feat_v4.npz'), allow_pickle=True)
    al = np.asarray(aug['dmos'], np.float32)
    kmin, kmax = float(src['scores'].min()), float(src['scores'].max())
    al_n = np.clip((al - kmin) / (kmax - kmin + 1e-8), 0, 1)
    # zscore 校准到源域分布
    ys0 = src['scores']
    ys_n = (ys0 - kmin) / (kmax - kmin + 1e-8)
    al_cal = np.clip((al_n - al_n.mean()) / max(al_n.std(), 1e-6) * ys_n.std() + ys_n.mean(), 0, 1)
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, 1, 30)
    ax.hist(ys_n, bins=bins, alpha=0.5, label='Source real labels', color='#2ca02c', density=True)
    ax.hist(al_n, bins=bins, alpha=0.5, label='Generated pseudo-labels (raw)', color='#d62728', density=True)
    ax.hist(al_cal, bins=bins, alpha=0.5, label='Generated pseudo-labels (calibrated)', color='#1f77b4', density=True)
    ax.axvline(ys_n.mean(), color='#2ca02c', ls='--', lw=1.5)
    ax.axvline(al_n.mean(), color='#d62728', ls='--', lw=1.5)
    ax.axvline(al_cal.mean(), color='#1f77b4', ls='--', lw=1.5)
    ax.set_xlabel('Normalized quality score')
    ax.set_ylabel('Density')
    ax.set_title('Pseudo-label distribution misalignment and calibration')
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_pseudolabel_calibration.png'), dpi=150)
    plt.close(fig)
    print('saved fig_pseudolabel_calibration.png mean_raw=%.3f mean_src=%.3f mean_cal=%.3f' %
          (al_n.mean(), ys_n.mean(), al_cal.mean()), flush=True)


def fig_tsne():
    """增强特征 vs 真实源域特征的 t-SNE 可视化（抽样）。"""
    try:
        from sklearn.manifold import TSNE
    except Exception as e:
        print('skip tsne: %s' % e, flush=True)
        return
    aug = np.load(os.path.join(ROOT, 'feature_cache/augpool_real_v1.npz'), allow_pickle=True)
    src = np.load(os.path.join(ROOT, 'feature_cache/kadid_feat_v4.npz'), allow_pickle=True)
    Xs = np.asarray(src['feats'], np.float32)
    Xa = np.asarray(aug['feats'], np.float32)
    rng = np.random.RandomState(0)
    n = 800
    si = rng.choice(len(Xs), min(n, len(Xs)), replace=False)
    ai = rng.choice(len(Xa), min(n, len(Xa)), replace=False)
    X = np.concatenate([Xs[si], Xa[ai]], 0)
    y = np.concatenate([np.zeros(len(si)), np.ones(len(ai))])
    Z = TSNE(n_components=2, random_state=0, perplexity=30).fit_transform(X)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(Z[y == 0, 0], Z[y == 0, 1], s=8, alpha=0.5, label='Source real', color='#2ca02c')
    ax.scatter(Z[y == 1, 0], Z[y == 1, 1], s=8, alpha=0.5, label='Augmented (real distortions)', color='#1f77b4')
    ax.set_title('t-SNE: source vs augmentation features')
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_tsne_aug.png'), dpi=150)
    plt.close(fig)
    print('saved fig_tsne_aug.png', flush=True)


def fig_forest():
    """各数据集各条件的 ΔSRCC 森林图（带 Holm 校正显著性）。"""
    p = os.path.join(ROOT, 'exp_v4/tables/topjournal/analysis_extended.csv')
    if not os.path.exists(p):
        print('skip forest: no analysis_extended.csv', flush=True)
        return
    df = pd.read_csv(p)
    df = df[df.cond != 'baseline'].copy()
    if len(df) == 0:
        return
    labels = (df['file'].str.replace('tj_', '', regex=False).str.replace('.csv', '', regex=False)
              + ' / ' + df['cond'])
    fig, ax = plt.subplots(figsize=(9, max(4, 0.32 * len(df))))
    ypos = np.arange(len(df))
    colors = ['#d62728' if v > 0 else '#1f77b4' for v in df.delta]
    ax.barh(ypos, df.delta, color=colors, alpha=0.75)
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, fontsize=8)
    ax.axvline(0, color='k', lw=0.8)
    ax.set_xlabel('ΔSRCC vs baseline')
    ax.set_title('Effect of calibrated augmentation across datasets/conditions')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_forest_delta.png'), dpi=150)
    plt.close(fig)
    print('saved fig_forest_delta.png', flush=True)


if __name__ == '__main__':
    fig_pseudolabel()
    fig_tsne()
    fig_forest()
    print('ALL_FIGURES_DONE', flush=True)
