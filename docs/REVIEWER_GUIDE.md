# Guide for Reviewers

Thank you for reviewing our submission. This page explains how to inspect the reproduction package. Reading the repository in a browser requires no setup; re-running the experiments requires the datasets and pretrained weights described below.

## 1. Inspect the repository (no execution required)

All evidence reported in the paper is available as static files that can be read directly on GitHub:

| What you want to check | Where to look |
|---|---|
| Main result (+0.0302 over 50 seeds) | `results/main_tables/Table1_main_50seeds.csv` |
| Generated vs real pool (0.6480 vs 0.4416) | `results/main_tables/Table2_*.csv` |
| Small-cluster inference (wild bootstrap p >= 0.24 at k=3) | `results/analysis/Table4_small_cluster_inference.csv` |
| Verified numeric source used during manuscript revision | `results/authoritative_numbers_corrected_stats.md` |
| Step-by-step reproduction with expected numbers | `docs/REPRODUCE.md` |
| Which file supports which paper table | `docs/FILE_MANIFEST.md` |

Click any file on GitHub to view its content. The CSV files open as tables in the browser.

## 2. Re-run the experiments

The scripts were developed on a Linux compute instance where the working root is `/mnt/workspace/genaug`. Two adjustments are needed on a different machine.

**Adjustment 1: paths.** Most scripts define a `ROOT` variable near the top, typically `ROOT = "/mnt/workspace/genaug"`. Change this to your local checkout directory. Scripts that embed absolute paths directly (for example `TAB = "/mnt/workspace/genaug/exp_v4/tables"`) need the same edit. `grep -r "/mnt/workspace" scripts/` lists every occurrence.

**Adjustment 2: data and weights.** This repository does not redistribute datasets or CLIP weights for licensing reasons. Obtain KADID-10k, LIVE IQA Release 2, CSIQ, TID2013 and the CLIP ViT-B/32 and ViT-L/14 checkpoints from their original sources (listed in the README), then place them under the expected dataset directories.

After those two adjustments, follow `docs/REPRODUCE.md`. Section 3 reproduces the main 50-seed result; sections 4 and 5 reproduce the cluster-robust replication and the intermediate control pools. Each section lists the expected numbers so you can verify that your run matches ours.

CPU is sufficient once CLIP features are cached. Feature extraction is the only step that benefits from a GPU.

## 3. Scope of the release

This repository contains the scripts, result tables, split definitions, seed lists, and feature-cache indices for the experiments reported in the paper. It does not contain datasets, pretrained weights, or cached feature arrays. The scripts are provided as a record of the exact computation, not as a turnkey pipeline.
