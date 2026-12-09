# File Manifest

Every script and result file in this repository, with the paper component it supports.

## docs

- `REVIEWER_GUIDE.md` — how reviewers inspect the package and re-run experiments

## scripts/data_prep

## docs

- `REVIEWER_GUIDE.md` — how reviewers inspect the package and re-run experiments

## scripts/data_prep

- `prepare_csiq.py`
- `prepare_kadid.py`
- `prepare_live.py`
- `prepare_tid2013.py`

## scripts/feature_build

- `build_real_aug_pool.py`
- `build_vitl_features.py`
- `gen_aug_gen.py`

## scripts/experiments

- `cd_gen10seed.py`
- `cluster_rerun_cpu_v1.py`
- `gpu_main.py`
- `intermediate_pools_cpu_v1.py`
- `run_canonical_crossdomain.py`
- `run_canonical_ood.py`
- `run_experiments_v4.py`
- `run_sota_zeroshot.py`
- `run_topjournal_matrix.py`
- `run_unified_sota.py`

## scripts/analysis

- `a2_small_cluster_inference.py`
- `analyze_ea21_qvr.py`
- `analyze_ea22_gate.py`
- `analyze_ea24_routeB.py`
- `analyze_ea25.py`
- `analyze_topjournal.py`
- `c1_tost_c2_sixdirect.py`
- `cluster_robust_main_v3.py`
- `export_fig_data.py`
- `iqa_save.py`
- `make_figures.py`

## results

- `results/authoritative_numbers_corrected_stats.md`
- `results/analysis/FDR_multiple_testing_20261128.csv`
- `results/analysis/Table4_small_cluster_inference.csv`
- `results/main_tables/Table1_main_50seeds.csv`
- `results/main_tables/Table2_generated_pool.csv`
- `results/main_tables/Table2_real_vs_generated_pool_baseline.csv`
- `results/supplement/canonical_vitb_kadid2live.csv`
- `results/supplement/canonical_vitl14_kadid2csiq.csv`
- `results/supplement/canonical_vitl14_kadid2live.csv`
- `results/supplement/cd_gen10seed.csv`
- `results/supplement/cross_domain_aug.csv`
- `results/supplement/cross_domain_hard.csv`
- `results/supplement/cross_domain_rank.csv`

## Paper table mapping

| Paper table | Result file |
|---|---|
| Table 1 (main setting) | results/main_tables/Table1_main_50seeds.csv |
| Table 2 (pool ablation) | results/main_tables/Table2_generated_pool.csv, Table2_real_vs_generated_pool_baseline.csv |
| Table 3 (intermediate controls) | docs/REPRODUCE.md section 5 |
| Table 4 (small-cluster inference) | results/analysis/Table4_small_cluster_inference.csv |
| Table 5 (2x2 label causal) | docs/REPRODUCE.md section 7 |
| Table 6 (interventions) | docs/REPRODUCE.md section 7 |
| Table 7 (label-free diagnostics) | docs/REPRODUCE.md section 7 |

## Instance-only analysis tables

The following tables were produced on the compute instance and are referenced by the analysis scripts. Their generation scripts are included in `scripts/analysis/`:

- `exp_v4/tables/analysis/ea1e2_E1_2x2_decisive.csv`
- `exp_v4/tables/analysis/ea15_live_csiq.csv`
- `exp_v4/tables/analysis/ea16_live2csiq.csv`
- `exp_v4/tables/analysis/ea18_srcc_contrasts.csv`
- `exp_v4/tables/analysis/ea19_summary.csv`
- `exp_v4/tables/analysis/ea21_quality_degeneracy.csv`
- `exp_v4/tables/analysis/ea22_joined.csv`
- `exp_v4/tables/analysis/ea24_routeB_summary.csv`
- `exp_v4/tables/analysis/ea25_contrasts.csv`
- `exp_v4/tables/p1_cluster_rerun_runs.csv`
- `exp_v4/tables/p1_cluster_rerun_result.json`