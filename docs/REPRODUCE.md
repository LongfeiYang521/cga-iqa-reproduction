# Reproduction Guide

## 1. Environment

```bash
pip install torch numpy pandas scipy scikit-learn pillow
```

The scripts were run on CPU after features were cached. GPU is optional and only speeds up feature extraction.

Expected directory layout on the machine that runs the experiments:

```
/mnt/workspace/genaug/
  datasets/kadid, live, csiq, tid2013
  feature_cache/kadid_feat_v4.npz
  feature_cache/live_feat_v4.npz
  feature_cache/augpool_gen_v1.npz
  feature_cache/augpool_real_v1.npz
  exp_v4/tables/
  exp_v4/tables/analysis/
```

Datasets and CLIP weights must be downloaded separately; they are not distributed here.

## 2. From raw data to cached features

```bash
python scripts/data_prep/prepare_kadid.py
python scripts/data_prep/prepare_live.py
python scripts/data_prep/prepare_csiq.py
python scripts/data_prep/prepare_tid2013.py

python scripts/feature_build/gen_aug_gen.py
python scripts/feature_build/build_real_aug_pool.py
python scripts/feature_build/build_vitl_features.py
```

`gen_aug_gen.py` constructs 1140 generated images from 57 training references (5 distortion families x 4 strengths), with pseudo-labels interpolated by degradation strength. `build_real_aug_pool.py` constructs the matched real-degradation pool with the same references and severity levels.

## 3. Main setting

```bash
python scripts/experiments/gpu_main.py --seeds 50
```

This runs one designated reference-disjoint split with 50 random seeds and writes `gpu_main.csv` with columns `line, seed, srcc, plcc, krcc, rmse, best_ep`, where `line` is `baseline` or `gen_w03`.

Expected check (50 paired seeds):

```
mean baseline SRCC   = 0.6760
mean augmented SRCC  = 0.7062
mean delta           = +0.0302
paired t             = 10.634
BCa 95% CI           = [+0.0249, +0.0359]
```

## 4. Cluster-robust replication

The main setting uses a single fixed split. To test whether the gain depends on split construction, the replication rebuilds ten independent reference-disjoint splits with five seeds each.

```bash
python scripts/experiments/cluster_rerun_cpu_v1.py --inspect
python scripts/experiments/cluster_rerun_cpu_v1.py
```

Outputs:
- `exp_v4/tables/p1_cluster_rerun_runs.csv` (50 paired runs with split labels)
- `exp_v4/tables/p1_cluster_rerun_result.json`

Expected check:

```
run-level mean of 50 paired runs = +0.0083
mean of ten split means          = +0.0083   (identical, equal split sizes)
cluster SE                       = 0.0175
cluster t                        = 0.47, df = 9
wild cluster bootstrap p         = 0.67 (B = 5000, seed = 42)
```

The contrast between +0.0302 under one fixed split and +0.0083 across ten independent splits is reported as evidence that the gain depends on split construction.

## 5. Intermediate control pools

These controls are constructed from the cached generated-pool features; no new images are generated and no new CLIP features are extracted.

```bash
python scripts/experiments/intermediate_pools_cpu_v1.py --inspect
python scripts/experiments/intermediate_pools_cpu_v1.py
```

Pools:
- `generated`: original generated features with their pseudo-labels
- `random_label`: same features, pseudo-labels permuted
- `shuffled_feat`: labels preserved, features permuted within each reference group
- `real_pool`: the matched real-degradation pool

Expected mean delta-SRCC over five seeds:

```
generated       +0.0254
random_label    +0.0319
shuffled_feat   +0.0167
```

Interpretation used in the paper: the drop under feature shuffling indicates that feature-label pairing carries information, while randomizing the numeric label values leaves a comparable gain. This control has five seeds and no cluster-level inference, so it identifies the role of label values within this protocol rather than establishing a general mechanism.

## 6. Small-cluster inference

```bash
python scripts/analysis/a2_small_cluster_inference.py
```

Reproduces `results/analysis/Table4_small_cluster_inference.csv`. At k=3 the parametric cluster t-test gives p values below 0.05 for some contrasts, while wild cluster bootstrap and randomization inference give p >= 0.24. The table therefore reports `n.a. (k=3)` in the cluster column and places the parametric values in the caption.

## 7. Diagnostics, gating, interventions and falsification

```bash
python scripts/analysis/analyze_ea21_qvr.py    # QVR / probe / ICC diagnostics
python scripts/analysis/analyze_ea22_gate.py   # gating strategies
python scripts/analysis/analyze_ea24_routeB.py # controlled interventions
python scripts/analysis/analyze_ea25.py        # split-expansion falsification
```

Key numbers to check:
- QVR: CSIQ 5.2556e-4, TID2013 7.0238e-5, KADID 1.3067e-5 (about 40x CSIQ/KADID)
- Gating: no-gate 0.6260, oracle 0.6288, composite gate 0.5929 (60 domain-and-seed points)
- Interventions: minimum BH-corrected cluster q = 0.32 across cells, 0.45 for the oracle column
- Falsification: +0.0292 (5 splits) becomes -0.0046 (25 splits), cluster p = 0.5566, BH q = 0.8014

`results/authoritative_numbers_corrected_stats.md` contains the verified numeric source used during manuscript review.

## 8. Note on file availability

Analysis tables produced directly on the compute instance (e.g. the per-cell intervention q values) are listed in `docs/FILE_MANIFEST.md` with their instance paths. Scripts that generate them are included in `scripts/analysis/`.
