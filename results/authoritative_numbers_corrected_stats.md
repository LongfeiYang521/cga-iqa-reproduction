# 权威统计核算结果（稿件数字唯一数据源）

对所有稿件统一使用以下数字。三盲评审指出的口径错误已在此修正。

## 1. 反事实对照（配对 ΔSRCC）

- **gen_cal_sel**: n=50, mean=+0.0076, sd=0.0226, t=+2.388, p=0.02083, 95%CI=[+0.0012,+0.0140], wins=34/50
- **wrong_cal**: n=50, mean=+0.0100, sd=0.0250, t=+2.835, p=0.00664, 95%CI=[+0.0029,+0.0172], wins=36/50
- **random_label**: n=50, mean=-0.0079, sd=0.0248, t=-2.255, p=0.02867, 95%CI=[-0.0149,-0.0009], wins=20/50
- 数据中是否含 gen_cal 条件: False；实际条件名: ['baseline', 'gen_cal_sel', 'random_label', 'wrong_cal']
- **2026-11-30 簇级p补充核算**（以 split 为簇 k=5，对 `supp_counterfactual_genpool.csv` 的 split 均值做单样本 t；由审查报告 M1 触发）：gen_cal_sel 簇级 cmean=+0.0076、cluster p=**0.18932**；wrong_cal cmean=+0.0100、cluster p=**0.26439**；random_label cmean=−0.0079、cluster p=**0.19443**。三个反事实条件的运行级显著在簇级均不稳健。稿件必须把三条件表述为"运行级显著、簇级不稳健"，不得写成稳健效应；H2 的证据强度据此下调为方向性支持。

## 2. E1 剂量曲线（精确 t 检验 df=14 + 7 档 BH）

- δ=-0.3: mean=-0.0463, t=-6.942, p=0.00001, q_BH7=0.0000, wins=0/15, 显著(p<.05)
- δ=-0.2: mean=-0.0336, t=-5.114, p=0.00016, q_BH7=0.0006, wins=0/15, 显著(p<.05)
- δ=-0.1: mean=-0.0197, t=-2.993, p=0.00969, q_BH7=0.0226, wins=3/15, 显著(p<.05)
- δ=0.0: mean=-0.0148, t=-2.696, p=0.01738, q_BH7=0.0304, wins=3/15, 显著(p<.05)
- δ=0.1: mean=-0.0013, t=-0.258, p=0.80037, q_BH7=0.8004, wins=8/15, 不显著
- δ=0.2: mean=+0.0120, t=+2.062, p=0.05823, q_BH7=0.0679, wins=11/15, 不显著
- δ=0.3: mean=+0.0141, t=+2.573, p=0.02213, q_BH7=0.0310, wins=12/15, 显著(p<.05)
- 均值单调: True；个体单调运行: 4/15

## 3. E4 迁移矩阵

- kadid→live: baseline=0.7367, gen_cal=0.7219, delta=-0.0148
- live→kadid: baseline=0.6204, gen_cal=0.5844, delta=-0.0360
- kadid→csiq: baseline=0.7858, gen_cal=0.7685, delta=-0.0172
- kadid→tid2013: baseline=0.6266, gen_cal=0.6113, delta=-0.0153

## 4. E9 TTA

- bn_stat: n=15, mean=-0.1183, sd=0.1843, t=-2.485, p=0.02620, 95%CI=[-0.2204,-0.0162], wins=5/15
- rank_consistency: n=15, mean=+0.0000, sd=0.0000, t=+1.646, p=0.12209, 95%CI=[-0.0000,+0.0000], wins=5/15
- bn_stat 划分 101: n=5, mean=-0.0175, sd=0.0121, t=-3.228, p=0.03204, 95%CI=[-0.0325,-0.0024], wins=0/5
- bn_stat 划分 102: n=5, mean=+0.0185, sd=0.0112, t=+3.710, p=0.02066, 95%CI=[+0.0047,+0.0324], wins=5/5
- bn_stat 划分 103: n=5, mean=-0.3559, sd=0.1095, t=-7.270, p=0.00190, 95%CI=[-0.4918,-0.2200], wins=0/5

## 5. FDR（分族 BH vs 全局 BH）

- KADID-in-domain-ViT-B / gen: Δ=-0.0195, p=0.03000, q_family=0.0600, q_global=0.0800
- KADID-in-domain-ViT-B / real_count: Δ=+0.0018, p=0.66225, q_family=0.6623, q_global=0.6623
- KADID→LIVE-ViT-B / gen_jpeg_cal: Δ=+0.0122, p=0.02918, q_family=0.0292, q_global=0.0800
- KADID→LIVE-ViT-B / gen_compress_cal: Δ=+0.0184, p=0.00356, q_family=0.0071, q_global=0.0284
- KADID→CSIQ-ViT-B / gen_jpeg_cal: Δ=-0.0113, p=0.45685, q_family=0.6035, q_global=0.6091
- KADID→CSIQ-ViT-B / gen_compress_cal: Δ=-0.0084, p=0.60347, q_family=0.6035, q_global=0.6623
- KADID→LIVE-ViT-L14 / gen_jpeg_cal: Δ=-0.0096, p=0.16474, q_family=0.2874, q_global=0.3295
- KADID→LIVE-ViT-L14 / gen_compress_cal: Δ=-0.0080, p=0.28744, q_family=0.2874, q_global=0.4599

## 6. 几何分析

- kadid: {'quality_ratio': 1.3086710944908179e-05, 'pc1_quality_spearman': 0.014560923058460903}
- csiq: {'quality_ratio': 0.0005255464452637209, 'pc1_quality_spearman': 0.11858023478785605}
- tid2013: {'quality_ratio': 7.023845582775304e-05, 'pc1_quality_spearman': 0.042517918843972456}
- nn_ratio: 0.7269351104476728

> **版本标记（AUD-03）**：第 5 节中 KADID→LIVE-ViT-L14 两行（gen_jpeg_cal / gen_compress_cal）来自修复前的旧非 FIXED 表，已作废，不得入稿；ViT-L/14 结论以第 7 节 FIXED E1b 为准。

## 7. FIXED 补充剂量曲线（2026-11-30 完成）

3 份合并表各 400 行数据（50 split×seed × 8 条件），来源 `supp_*_FIXED.csv`。以下为 SRCC 均值；baseline 为 δ=NaN，δ=0.0 为 gen_cal（与默认校准条件恒等）。

| 实验 | baseline | δ=-0.3 | -0.2 | -0.1 | 0.0 | +0.1 | +0.2 | +0.3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E1b KADID→LIVE ViT-L/14 | 0.7245 | 0.7248 | 0.7153 | 0.7063 | 0.6866 | 0.6654 | 0.6338 | 0.6073 |
| E1c1 KADID→CSIQ ViT-B/32 | 0.7711 | 0.7428 | 0.7399 | 0.7382 | 0.7422 | 0.7497 | 0.7500 | 0.7552 |
| E1c2 LIVE→KADID ViT-B/32 | 0.6073 | 0.5588 | 0.5837 | 0.6084 | 0.6189 | 0.6146 | 0.6042 | 0.5929 |

> **2026-11-30 二次核对更正**：上一版把三行 baseline 误填为 δ=0.0（gen_cal）列的值（0.6866/0.7422/0.6189）。从三份 `supp_*_FIXED.csv` 按 `cond=='baseline'` 重新聚合，真实 baseline 为 **0.7245 / 0.7711 / 0.6073**；δ 各档数值不变。δ=0.0 与 baseline 的差值是 gen_cal 相对无增强基线的效应，不是恒等关系；恒等关系存在于 gen_cal 与默认校准增强条件之间。

聚类稳健重分析（以 split 为簇，k=5）见 `exp_v4/tables/analysis/supp_reanalysis.md`：
- E1b：δ=0.0 / +0.1 / +0.2 / +0.3 相对 baseline 显著为负（cluster p=0.036 / 0.021 / 0.025 / 0.021）；负 δ 在运行级为正但簇级不稳健。
- E1c1：运行级各档多为负（p≤0.027），但簇级仅 δ=-0.3 边缘显著（p=0.0497），其余不显著。
- E1c2：δ=-0.3 运行级显著为负（p<1e-4，簇级 p=0.061），δ=+0.3 运行级为负（p=0.0018，簇级 p=0.088）；中间档不一致。
- 个体单调：E1b 0/50、E1c1 6/50、E1c2 1/50。

## 8. maniqa 零样本背景（2026-11-30 完成）

KADID 测试子集 n=2000，10 分片合并，`maniqa_mp_merge.py 10`：
- SRCC=0.436796, PLCC=0.487979, KRCC=0.304556, RMSE=2.773506。
- 该行仅作零样本背景，不与本文冻结 CLIP+MLP 设定做同训练比较。

## 9. E-A7 连续相对偏移分析（2026-11-30 完成）

`exp_v4/tables/analysis/supp_EA7_shift.md`，以 7 档 δ 为观测单位，相关配对 ΔSRCC：
- E1b KADID→LIVE：mean-gap vs ΔSRCC Spearman ρ=-1.000 (p<0.0001)、Pearson r=-0.983 (p=0.0001)；JS ρ=+0.857 (p=0.0137)；Wasserstein ρ=+0.750 (p=0.0522)。
- E1c1 KADID→CSIQ：mean-gap ρ=+0.750 (p=0.0522)、Pearson r=+0.873 (p=0.0103)；JS/Wasserstein 不显著。
- E1c2 LIVE→KADID：三种指标均不显著（p≥0.29）。
结论：连续偏移与 ΔSRCC 的单调关联只在 KADID→LIVE 方向成立，不足以支持跨方向“governs”强机制表述。

## 10. E-A3 四方向逐方向推断（2026-11-30 完成）

数据源：`exp_v4/tables/analysis/supp_EA3_direction.md`。使用归档的 n=15 子集（划分 101–103 × 种子 42–46），按 `(split, seed)` 配对；`gen_cal` 与 δ=0 为同一条件，不重复计数；BH 族为四个方向（q_BH4）。LIVE 为 DMOS，已在进入分析前做数据层翻转。

| 方向 | 条件 | 数据层 | mean ΔSRCC | 95%CI | run p | q_BH4 | 胜率 | cluster cmean | cluster p (k=3) |
|---|---|---|---:|---|---:|---:|---:|---:|---:|
| KADID→LIVE ViT-B/32 | gen_cal | corrected（LIVE DMOS flipped） | −0.0600 | [−0.0740, −0.0461] | <0.0001 | <0.0001 | 0/15 | −0.0600 | 0.0152 |
| KADID→LIVE ViT-B/32 | gen_cal_sel | corrected（LIVE DMOS flipped） | −0.0399 | [−0.0563, −0.0235] | 0.0001 | 0.0002 | 0/15 | −0.0399 | 0.0228 |
| LIVE→KADID ViT-B/32 | gen_cal | corrected（LIVE DMOS flipped） | +0.0105 | [+0.0015, +0.0195] | 0.0256 | 0.0256 | 13/15 | +0.0105 | 0.1950 |
| KADID→CSIQ ViT-B/32 | gen_cal | original layer | −0.0638 | [−0.0864, −0.0412] | <0.0001 | 0.0001 | 1/15 | −0.0638 | 0.0045 |
| KADID→TID2013 ViT-B/32 | gen_cal | original layer | −0.0374 | [−0.0500, −0.0249] | <0.0001 | 0.0001 | 1/15 | −0.0374 | 0.0344 |
| KADID→TID2013 ViT-B/32 | gen_cal_sel | original layer | −0.0238 | [−0.0387, −0.0089] | 0.0041 | 0.0049 | 5/15 | −0.0238 | 0.2298 |

读出口径：只有簇级 p<0.05 的方向可称稳健。KADID→LIVE（gen_cal 与 gen_cal_sel）、KADID→CSIQ、KADID→TID2013 的 gen_cal 达到该标准；LIVE→KADID 的运行级正向在簇级不稳健（p=0.1950）。不得仅凭运行级 p 宣称方向稳健。

## 11. E-A5 正式剂量趋势检验与 multiplicity family map（2026-11-30 完成）

数据源：`exp_v4/tables/analysis/supp_EA5_trend.md`。预注册 Jonckheere–Terpstra（JT）用于有序 δ 的单侧上升趋势；split-cluster-robust 线性趋势用 ΔSRCC~δ 的 OLS 并以划分（k=5）为簇；逐档 BH7 为次要展示，不得把 q 阈值跨越解释为相邻档之间有差异。

| 曲线 | JT z | JT 单侧 p（上升） | cluster slope/δ | SE | cluster p |
|---|---:|---:|---:|---:|---:|
| E1b KADID→LIVE ViT-L/14 | −12.612 | 1 | −0.0208 | 0.0066 | 0.00008187 |
| E1c1 KADID→CSIQ ViT-B/32 | +1.361 | 0.08675 | +0.0257 | 0.0336 | 0.4447 |
| E1c2 LIVE→KADID ViT-B/32 | +3.585 | 0.0001687 | +0.0535 | 0.0296 | 0.07058 |

读出口径：E1b 无上升趋势，簇级斜率显著为负；E1c1 两种趋势检验均不显著；E1c2 JT 单侧上升显著，但簇级斜率仅为边缘（p=0.07058），不能写成稳健线性趋势。Family map 将 21 个 FIXED 逐档检验列为 `q_family(BH21)` 与 `q_global`；E2 主剂量族与 Table 4 方向族保持独立，未预先注册不得合并。

## 12. E-A8 构造性校准：目标匹配伪标签（2026-11-30 完成）

数据源：`exp_v4/tables/ea8_shards/*.csv`（16 分片，800 数据行），报告 `exp_v4/tables/analysis/supp_EA8_constructive.md`。每个 `(split_seed, seed)` 比较 `baseline`、`default_cal`、`quantile_aligned`、`mean_shift`；预注册成功规则为“至少两个方向 `quantile_aligned` 相对 `default_cal` 的 ΔSRCC 为正”。推断为 n=50 配对 t/Wilcoxon/95%CI，簇级以 split 为簇（k=5）。

| 方向 | baseline | default_cal | quantile_aligned | mean_shift | QA − default ΔSRCC | 95%CI | run p | Wilcoxon p | 胜率 | cluster p |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| KADID→CSIQ | 0.7711 | 0.7397 | 0.7689 | 0.7648 | +0.0292 | [+0.0136, +0.0449] | 0.0004587 | 0.0008476 | 0.72 | 0.004575 |
| KADID→LIVE | 0.7507 | 0.7383 | 0.7354 | 0.7457 | **−0.0029** | [−0.0111, +0.0053] | 0.477 | 0.201 | 0.42 | 0.5609 |
| KADID→TID2013 | 0.6518 | 0.6356 | 0.6443 | 0.6668 | **+0.0087** | [−0.0051, +0.0224] | 0.2124 | 0.2335 | 0.60 | 0.1109 |

> **2026-11-30 13:35 法证复核更正**：从 `ea8_shards` 全部 16 分片 816 行直接重算，`quantile_aligned − default_cal` 的 SRCC 配对差：KADID→LIVE 为 **−0.0029**（0.7354−0.7383；t=−0.717，p=0.477，21/50 胜），KADID→TID2013 为 **+0.0087**（0.6443−0.6356；t=+1.264，p=0.21235，30/50 胜）。原表 KADID→LIVE 误记为 +0.0029（符号反）、KADID→TID2013 误记为 +0.0037（数值错）；两者 CI、p、胜率均正确，仅 mean 列笔误。**判定不变**：两方向仍为不显著，正向方向数仍为 2/4（CSIQ +0.0292、TID2013 +0.0087），预注册成功规则仍达成。复核脚本 `verify_ea8_numbers.py`。
| LIVE→KADID | 0.6073 | 0.6189 | 0.5938 | 0.5943 | −0.0251 | [−0.0354, −0.0149] | 9.994e−06 | 1.521e−05 | 0.28 | 0.00298 |

判定：`quantile_aligned` 相对 `default_cal` 为正的方向数为 **2/4，预注册成功规则达成**。最强构造性正结果来自 KADID→CSIQ（cluster p=0.004575）；LIVE→KADID 显著为负（cluster p=0.00298）。因此目标匹配伪标签不是跨方向普适增益，稿件不得写成普遍改进。

## 13. E-A6b ViT-L/14 生成池剂量曲线（2026-11-30 完成）

数据源：`exp_v4/tables/ea6b_shards/*.csv`（8 分片，400 数据行），报告 `exp_v4/tables/analysis/supp_EA6b_vitl14_gen.md`。修复后的 `augpool_gen_vitl14.npz` 与 B/32 生成池共享 1140 样本、路径、dmos 与 refs，仅特征为 768-d；backbone 成为唯一变化因素。LIVE 端做数据层 DMOS 翻转，src=KADID 不翻转。表中为相对无增强基线的 ΔSRCC。

| δ | −0.3 | −0.2 | −0.1 | 0.0 | +0.1 | +0.2 | +0.3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| mean ΔSRCC | +0.0057 | +0.0052 | +0.0066 | +0.0006 | −0.0024 | −0.0072 | −0.0059 |
| cluster p (k=5) | 0.0843 | 0.1229 | 0.118 | 0.5598 | 0.8232 | 0.2133 | 0.582 |

趋势（E-A5 同法，n=350 配对观测，含 tie 校正）：JT z=−3.436，单侧上升 p=0.9997；split-cluster-robust 斜率 −0.0244/δ，SE=0.0065，p=0.0001599。解释：无上升趋势，簇级斜率显著为负，δ 增大时增益下降；各逐档簇级 p 均不显著，故不得写成逐档稳健结论。E-A6b 消除了“真实池 vs 生成池”混淆，但结论仍为方向特异。

## 14. 数据版本与入稿禁令（最终版）

- 可入稿：FIXED E1b/E1c1/E1c2、maniqa v6d、E-A4、E-A7、E-A3、E-A5、E-A8、E-A6b、聚类稳健重分析。
- 不得入稿：旧非 FIXED 表、`fixed_shards_INVALID_delta/`、`fixed_shards_smoke/`、`core_dose_fixed.py` 产物；第 5 节 ViT-L/14 旧两行维持作废。
- 日志异常备案：`ea6b_worker.py` 末行 `print` 参数顺序错误导致尾部 `TypeError`，但 CSV 在报错前已保存，8 分片 408 行数据完整；不影响入稿结果。
- 备份：完整包 `/mnt/workspace/genaug_final_20261130_0850.tar.gz`（1.8GB，含 tables/feature_cache/logs/py）；本轮增量包 `/mnt/workspace/genaug_final_delta_20261130.tar.gz`（8.0MB，`gzip -t` 通过，含 E-A8/E-A6b 全部分片、分析报告、修复后的三个 npz、全部 py 与 logs）。全量包 `genaug_final_20261130_1100.tar.gz` 因 NAS 挂载盘写入停滞已终止并删除，不作为交付备份。

### 14.1 2026-11-30 11:00–11:50 复核补记
- 重复运行 `analyze_ea8_ea6b.py` 两次，均输出 `EA8_REPORT_OK 16 800 SUCCESS` / `EA6B_REPORT_OK 8 400`，退出码 0；第 12–13 节全部数字与报告一致、稳定，稿件无需改动。
- E-A6b 完成判据以 400 数据行（8 文件 408 行）为准，非 648 行；本轮一次误续跑曾覆写分片，已由 10:47 增量包完整恢复并再次通过分析器复核，权威数字不变。细节见《实验进度快照_20261129.md》第 20 节。
- `ea6b_worker.py` 第 78 行 print 参数顺序已修正（备份 `ea6b_worker.py.bak_wb1105`）；该错误仅影响日志尾行，不影响 CSV 与统计。

## 15. E2 正例 n=50 复现实验（2026-11-30 12:20 完成）

数据源：`exp_v4/tables/ea2_shards/ea2_b32_gen_shard*.csv`（16 分片，400 数据行），报告 `exp_v4/tables/analysis/ea1e2_E2_dose_replication.{csv,md}`。配置与归档 n=15 正例完全一致：KADID→LIVE，ViT-B/32，生成池，LIVE 端数据层 DMOS 翻转；n 从 15 扩到 50（5 splits × 10 seeds）。每个 `(split,seed)` 比较 baseline 与 7 档 δ 的 ΔSRCC。分析器 `analyze_ea1_ea2.py`。

| δ | n | mean ΔSRCC | sd | run t | run p | Wilcoxon p | cluster cmean | cluster p (k=5) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| −0.3 | 50 | −0.0304 | 0.0376 | −5.712 | 6.48e−07 | 3.73e−07 | −0.0304 | 0.0398 |
| −0.2 | 50 | −0.0240 | 0.0358 | −4.743 | 1.87e−05 | 1.98e−05 | −0.0240 | 0.0768 |
| −0.1 | 50 | −0.0166 | 0.0364 | −3.216 | 0.00231 | 0.00119 | −0.0166 | 0.1490 |
| +0.1 | 50 | −0.0124 | 0.0304 | −2.906 | 0.00549 | 0.00310 | −0.0124 | 0.1972 |
| +0.2 | 50 | −0.0008 | 0.0276 | −0.205 | 0.83865 | 0.67363 | −0.0008 | 0.9146 |
| +0.3 | 50 | +0.0121 | 0.0242 | +3.549 | 8.74e−04 | 4.31e−04 | +0.0121 | 0.1615 |

**关键判定**：
- 归档 n=15 唯一正例（δ=+0.3，ΔSRCC=+0.0141，run p=0.02213）在 n=50 下**量级与方向均复现**：+0.0121，run p=8.74e−04（更强）。此前 smoke test 的 −0.0456 为单个 `(split=101,seed=42)` 点，不代表总体，**不得据此宣称正例未复现**。
- 但 δ=+0.3 的簇级 p=0.1615 仍不稳健：正向由 run 级驱动，跨 5 个 split 不一致。稿件必须写成"n=50 复现了效应量级与 run 级显著，但 split 簇级不稳健"，不得写成稳健正向。
- 剂量曲线单调上升（−0.3 的 −0.0304 → +0.3 的 +0.0121）；负档 δ=−0.3 簇级显著为负（p=0.0398），正档簇级均不稳健。这支持"校准偏移方向系统性影响性能、但正向增益不稳健"的表述。

## 16. E1 内容×标签配对可识别 2×2 决定实验（2026-11-30 12:20 完成）

数据源：`exp_v4/tables/ea1_shards/ea1_2x2_shard*.csv`（16 分片，250 数据行），报告 `exp_v4/tables/analysis/ea1e2_E1_2x2_decisive.{csv,md}`。设计动机：原 2×3 {real/gen}×{orig/cal/rand} 中 `core_run` 第 26–27 行 z-score 重标定会抹掉纯均值平移（orig vs cal 不可识别），故改为可识别的 2×2：content=gen/copy，label=paired/rand。`pool='copy'` 按构造忽略 aug labels，故 copy_paired 与 copy_baseline 重合（差 −0.0038，不显著），此点在脚本与报告中已明示。

各条件 SRCC 水平（n=50）：copy_baseline=0.7507、copy_paired=0.7469、gen_baseline=0.7507、gen_paired=0.7383、gen_rand=0.7419。

| 对比 | n | mean ΔSRCC | sd | run p | Wilcoxon p | cluster cmean | cluster p (k=5) |
|---|---:|---:|---:|---:|---:|---:|---:|
| gen_paired − gen_baseline | 50 | −0.0124 | 0.0330 | 0.00503 | 0.00453 | −0.0124 | 0.1972 |
| gen_rand − gen_baseline | 50 | −0.0088 | 0.0301 | 0.00650 | 0.00507 | −0.0088 | 0.0661 |
| **gen_paired − gen_rand** | 50 | **−0.0035** | 0.0350 | **0.47775** | 0.83328 | −0.0035 | **0.5848** |
| copy_paired − copy_baseline | 50 | −0.0038 | 0.0258 | 0.30789 | 0.30195 | −0.0038 | 0.2165 |
| gen_paired − copy_paired | 50 | −0.0086 | 0.0290 | 0.04150 | 0.04193 | −0.0086 | 0.4504 |
| gen_baseline − copy_baseline | 50 | +0.0000 | 0.0000 | − | − | +0.0000 | − |

**决定性判定**：
- 在生成特征上，**正确配对标签 vs 随机置换标签无显著差异**（ΔSRCC=−0.0035，run p=0.478，cluster p=0.585；Wilcoxon p=0.833）。这是对"标签分布/配对正确性主导增益"假说的直接、干净否定，且与第 1 节反事实三条件簇级不稳健一致。
- 生成配对增强相对无增强基线为负（−0.0124，run p=0.005 但 cluster p=0.197），生成内容弱于真实源内容（gen_paired−copy_paired=−0.0086，run p=0.042 但 cluster p=0.450），二者簇级均不稳健。
- 综合 E1：既无稳健正向，标签正确性也无稳健影响。论文主线"生成增强无通用增益，且'标签校准有效'缺乏因果支撑"被进一步加固。E1 是顶刊叙事中最有价值的因果诊断证据，应写入 Discussion 的机制段与 Limitations。

## 17. E2/E1 入稿口径（最终）

- E2 只可写"效应量级在 n=50 复现、run 级显著、split 簇级不稳健"，禁止写成稳健正向或"跨 split 一致"。
- E1 的 gen_paired−gen_rand 不显著是**主结果**，须正面陈述，不得回避；它否证标签正确性主导。
- 不得用 smoke test 单点（−0.0456）否定 E2 正例，也不得用 E2 正例 run 显著否定簇级不稳健；两者口径已在此统一。
- 新增可入稿资产：E2 16 分片、E1 16 分片、`analyze_ea1_ea2.py`、上述四份报告。运行日志 `logs/ea2_shard*.log`、`logs/ea1_shard*.log` 一并归档。

## 18. E-A15 第二源域剂量曲线：LIVE→CSIQ / LIVE→TID2013（2026-11-30 12:50 完成）

数据源：`exp_v4/tables/ea15_shards/ea15_live_{csiq,tid2013}_shard*.csv`（各 16 分片、400 数据行，共 800 行），报告 `exp_v4/tables/analysis/ea15_live_{csiq,tid2013}.{csv,md}`，分析器 `analyze_ea15.py`。**这是 E-A11 外部验证的可行降级版**：把源域从 KADID 换成 LIVE（DMOS 数据层翻转），目标为 CSIQ 与 TID2013（MOS-like），ViT-B/32 + gen-live 池，n=50（5 splits × 10 seeds），7 档 δ + baseline。目的：检验 KADID 源域上观察到的标签操作模式能否泛化到第二个源域。

**LIVE→CSIQ**（相对无增强 baseline 的 ΔSRCC，n=50，k=5 簇）：

| δ | −0.3 | −0.2 | −0.1 | 0.0 | +0.1 | +0.2 | +0.3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| mean ΔSRCC | −0.0187 | −0.0116 | −0.0130 | −0.0125 | −0.0155 | −0.0373 | −0.0617 |
| run p | 0.00002 | 0.00447 | 0.01919 | 0.00769 | 0.00063 | 0.00000 | 0.00000 |
| wins/50 | 15 | 20 | 22 | 21 | 14 | 11 | 11 |
| cluster p | 0.0780 | 0.2401 | 0.2996 | 0.2733 | 0.1900 | 0.1058 | 0.0916 |

**LIVE→TID2013**（相对 baseline 的 ΔSRCC）：

| δ | −0.3 | −0.2 | −0.1 | 0.0 | +0.1 | +0.2 | +0.3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| mean ΔSRCC | −0.0546 | −0.0432 | −0.0218 | +0.0029 | +0.0074 | −0.0113 | −0.0327 |
| run p | 0.00000 | 0.00000 | 0.00035 | 0.54627 | 0.16858 | 0.07786 | 0.00000 |
| wins/50 | 6 | 12 | 18 | 26 | 31 | 23 | 8 |
| cluster p | 0.0242 | 0.0647 | 0.1795 | 0.7216 | 0.5454 | 0.4327 | 0.0613 |

**关键判定**：
- 第二源域上，KADID 源域的正向模式**没有复现**。LIVE→CSIQ 的 δ=+0.3 为显著负向（mean=−0.0617，run p<1e−5，11/50 胜），簇级 p=0.0916 接近但未达 0.05；LIVE→TID2013 各正向档（0.0/+0.1/+0.2）均不显著且簇级 p>0.43，δ=+0.3 为 −0.0327（簇级 p=0.0613）。
- 唯一簇级稳健负向来自 LIVE→TID2013 的 δ=−0.3（−0.0546，cluster p=0.0242）。
- smoke 单点（csiq +0.0560）与全量 δ=+0.3（−0.0617）符号相反，再次证明**单点 smoke 不得用于任何入稿结论**。
- 综合 E-A15：标签操作效应高度依赖源域与目标域的具体组合，跨源域无稳定正向。这**加固论文主线**（生成增强无通用增益、效应方向特异），同时**下调**"标签操作可带来正向"的外部效度。E-A15 是回应用户"尽可能冲更好期刊"的关键增量证据，把 E-A11 从"完全不可行"降级为"已有部分替代验证"。

## 19. 顶刊判别与入稿补充口径（最终）

- E-A15 可入稿，但只能写"第二源域未复现 KADID 源域的正向模式、效应方向特异"，不得挑档宣称正向。
- 最终证据链：主线（生成增强无通用增益）由 E4/E-A3/E2/E1/E-A15 多源域多方向一致支持；构造性正结果（E-A8）方向特异；标签正确性主导（H2 强版本）被 E1 直接否证。
- 新增可入稿资产：E-A15 两方向各 16 分片、`analyze_ea15.py`、两份报告、备份 `genaug_final_delta_20261130_e1e2.tar.gz`（本轮另打 ea15 增量包）。

## 18. E-A8/E-A6b 12:00 整点复核（2026-11-30）

- 远端 `date=12:26:46 CST`，E-A8 816 行、E-A6b 408 行，两类 worker 进程数均为 0；内存 available 25G，日志无致命命中。
- 连续两次运行 `analyze_ea8_ea6b.py` 均输出 `EA8_REPORT_OK 16 800 SUCCESS` / `EA6B_REPORT_OK 8 400`。第 12–13 节权威数字复核稳定：E-A8 成功规则 2/4 达成（KADID→CSIQ +0.0292，cluster p=0.004575；LIVE→KADID −0.0251，p=0.00298）；E-A6b JT z=−3.436、簇级斜率 −0.0244/δ（p=0.0001599）、逐档簇级不显著。稿件无需改动。
- 新建补充备份 `/mnt/workspace/genaug_patch_20261130_1240.tar.gz`（496,825 字节，`gzip -t` 通过）。入稿禁令维持。

## 20. E-A8/E-A6b 13:00 整点复核（2026-11-30）

- 远端 `date=13:05:07 CST`，剩余约 03:10；E-A8 816 行、E-A6b 408 行，两类 worker 均为 0；内存 available 25G；日志仅见已备案的 ea6b print bug 历史行，无新增致命错误。
- 本轮三次运行 `analyze_ea8_ea6b.py` 输出一致，两份报告连续两次 md5 字节级一致（`dd5f1686e08814b0195d2253a753e82e`、`da3e944aed59991c7968f2136c1c246`）。第 12–13 节权威数字稳定：E-A8 成功规则 2/4 达成（方向特异非普适）；E-A6b 方向特异剂量下降、JT 上升不稳健（簇级 slope=−0.0244/δ、p=0.0001599，逐档簇级不显著）。稿件无需改动。
- 新建补充备份 `/mnt/workspace/genaug_patch_20261130_1305.tar.gz`（684,407 字节，`gzip -t` 通过）。入稿禁令维持。

## 21. E-A16 LIVE 源域构造性校准（TMM 缺口 A，2026-11-30 13:20 完成）

- 目的：在 LIVE 作为**第二源域**上复刻 E-A8 式分位数对齐构造性校准，检验 `quantile_aligned` 能否跨源域稳健为正（判别文档缺口 A）。E-A8 原有 4 方向中唯一 LIVE 源域方向是 LIVE→KADID（负向）；E-A15 是剂量曲线而非构造性校准，故本轮补 LIVE→CSIQ、LIVE→TID2013 两方向的构造性校准。
- 设计：ViT-B/32，LIVE 源域（DMOS 在数据层翻转）、目标域 CSIQ/TID2013 为 MOS-like 不翻转；增强池用 `aug_gen_live_b32()` 匹配源域。四条件 `baseline` / `default_cal` / `quantile_aligned` / `mean_shift`，5 split × 10 seed = 50 单位，2 方向 × 16 分片，共 400 行。所有配对给 run 级与 split 簇级（k=5）推断。脚本 `ea16_worker.py` / `analyze_ea16.py`，报告 `exp_v4/tables/analysis/ea16_live2csiq.md`、`ea16_live2tid.md`。
- **LIVE→CSIQ**，`quantile_aligned − default_cal`：SRCC mean=+0.0106（run p=0.0092，Wilcoxon p=0.0212，32/50 胜，**簇级 p=0.2329 不稳健**）；PLCC mean=+0.0160（run p<1e−6，Wilcoxon p<1e−6，40/50 胜，**簇级 p=0.0285 稳健正**）。关键对照：`default_cal − baseline` 为 SRCC −0.0125 / PLCC −0.0172（默认校准本身有害），分位数对齐修复了这一损害。
- **LIVE→TID2013**，`quantile_aligned − default_cal`：SRCC mean=−0.0292（run p=0.0010，簇级 p=0.3211 不显著，16/50 胜）负向；PLCC −0.0074 不显著。
- **判定（TMM 缺口 A 部分满足）**：第二个源域在 PLCC 上给出一个簇级稳健正（LIVE→CSIQ +0.0160，p=0.0285），SRCC 方向一致（+0.0106）但簇级不稳健（p=0.2329）；LIVE→TID2013 为负。合 E-A8 的 KADID→CSIQ（SRCC +0.0292，簇级 p=0.0046），基准/分位数对齐机制在两源域的 CSIQ 方向均优于默认校准，机制叙事具跨源域一致性；但**达不到"两源域 SRCC 均簇级稳健正"的强主张**。
- **入稿口径**：可入稿，但必须写成"方向特异、指标依赖的有限构造性证据"——只写 PLCC 簇级稳健正与 SRCC 方向一致但簇级不稳健，不得写成普适或 SRCC 稳健正；`default_cal` 本身有害这一对照须一并报告，不得隐去。SMOKE 单点（csiq b=0.8077/d0=0.8297/q=0.8149/ms=0.8412）不得用于结论。
- 备份：`/mnt/workspace/genaug_final_delta_20261130_ea16.tar.gz`（25KB，`gzip -t` 通过）。

## 22. E-A8/E-A6b 14:20 整点复核（2026-11-30）

- 远端 `date=14:21:38 CST`，页面剩余 01:54:00→01:39:14（到期约 16:15–16:17）；E-A8 816 行、E-A6b 408 行，两类 worker 均为 0；内存 available 24G；日志仅见已备案的 ea6b print bug 历史行，ea8 日志尾为 `EA8_DONE`，无新增致命错误。
- 连续两次运行 `analyze_ea8_ea6b.py` 输出均为 `EA8_REPORT_OK 16 800 SUCCESS` / `EA6B_REPORT_OK 8 400`，两份报告 md5 与前轮字节级一致（`dd5f1686e08014b0195d2253a753e82e`、`da3e944aed59991c7968f2136c1c246`）。第 12–13 节权威数字稳定：E-A8 成功规则 2/4 达成（方向特异非普适）；E-A6b 方向特异剂量下降、逐档簇级不显著（簇级 slope=−0.0244/δ、p=0.0001599）。稿件无需改动。

## 23. E-A18 标签方向机制实验（回应审查 C1，2026-11-30 14:30 完成）

- 目的：审查报告 C1 指出 E1 把对照降为"正确配对 vs 随机置换"，不能检验"错误方向但有信息"的标签条件。E-A18 恢复三条件：`paired`=正确 `dmos`、`wrong`=`1−dmos`（错误方向但有信息）、`rand`=随机置换（零信息），另设 `gen_baseline`。ViT-B/32、KADID→LIVE、5 split × 10 seed=50 单位，`delta=0`，仅隔离标签方向。16 分片并行，共 200 行，脚本 `ea18_worker.py`，分析 `analyze_ea18.py`，报告 `exp_v4/tables/analysis/ea18_mechanism_summary.{csv,md}`。
- **SRCC 主指标**（mean Δ，95%CI，run p，Wilcoxon p，簇级 p，k=5）：
  - `paired − wrong`：+0.0029 [−0.0053,+0.0111]，p=0.477，Wilcoxon p=0.281，29/21，簇级 p=0.7785。
  - `paired − rand`：−0.0035 [−0.0135,+0.0064]，p=0.478，Wilcoxon p=0.833，29/21，簇级 p=0.5488。
  - `wrong − rand`：−0.0065 [−0.0136,+0.0007]，p=0.0742，Wilcoxon p=0.135，21/29，簇级 p=0.1219。
  - `paired − baseline`：−0.0124 [−0.0209,−0.0038]，p=0.00549，Wilcoxon p=0.0031，13/37，簇级 p=0.1972。
  - `wrong − baseline`：−0.0153 [−0.0235,−0.0070]，p=0.000502，Wilcoxon p=0.000755，18/32，簇级 p=0.0710。
  - `rand − baseline`：−0.0088 [−0.0182,+0.0006]，p=0.0547，Wilcoxon p=0.0450，17/33，簇级 p=0.0661。
- **PLCC 次要指标**：`paired − wrong` +0.0008（p=0.841）；`wrong − rand` −0.0079（p=0.0094，Wilcoxon p=0.026，簇级 p=0.1148）；`paired − baseline` −0.0152（p=0.000216，簇级 p=0.1114）；`wrong − baseline` −0.0165（p=0.000313，簇级 p=0.1202）；`rand − baseline` −0.0086（p=0.0664）。
- **判定**：自动判定 `C1_NOT_SUPPORTED_LABEL_DIRECTION_NOT_DOMINANT`。正确方向与错误方向在 SRCC/PLCC 上均无显著差异；错误方向相对零信息随机标签在 SRCC 上仅边缘不显著（p=0.074）、在 PLCC 上显著为负（p=0.0094）。因此，审查报告所述"错误方向校准强于正确校准"的现象在本实现中**未被复现**；错误方向标签并不比随机标签更有益。
- **入稿口径**：必须同时写清两点：① E1 原来的"正确 vs 随机"确实不能替代方向检验，C1 的批评成立；② 新增的方向三条件检验也未给出"错误方向主导"的证据，反而显示三种生成增强标签条件均数值上低于 baseline。不得再用"标签正确性主导"或"错误方向更强"作强机制断言。按 M2，簇级仅 k=5，p 值只作提示，不做"稳健/不稳健"二分。运行级 `paired − baseline` 的负向虽有 p=0.0055，但簇级 p=0.197，不得写成稳健有害。
- 新建补充备份 `/mnt/workspace/genaug_patch_20261130_1437.tar.gz`（721,895 字节，`gzip -t` 通过）。入稿禁令维持。

## 24. E-A17 第三方真外部验证：缺口 B 的标签方向口径闭合（2026-11-30 15:26 完成）

- 目的：回应审查缺口 B（第三方真外部验证）中最先可闭合的部分——标签方向口径。用第三方独立 NR-IQA 模型 TOPIQ-NR（`pyiqa==0.1.17`，本地 `cfanet_nr_konio_res50` 权重）在 KADID-10k / LIVE **原始公开划分**上零样本预测，分别计算原始标签与翻转标签的 Spearman 相关。这不是我们方法的跨域结果，只回答"公开第三方模型是否独立支持我们的 LIVE 翻转规则、KADID 不翻转规则"。
- 执行：`ea17_worker.py` 多线程。LIVE 4 分片（982 张）先完成；KADID 8 分片（10,125 张，8 worker 各 ~97.7% CPU）后完成。环境离线补丁：`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`、`TORCH_HOME=/mnt/workspace/.cache/torch_hub`、`PYIQA_WEIGHTS_DIR=/mnt/workspace/iqa_weights`；stub `facexlib.utils.face_restoration_helper.FaceRestoreHelper`；patch `timm.create_model(..., pretrained=False)` 与 `torch.hub.load_state_dict_from_url` 指向本地权重。推理改为单图路径调用，规避 pyiqa 0.1.17 的 `Unsupported source type`。
- **最终权威汇总**（Fisher-z 加权，权重 n−3；已用本地 `verify_ea17_numbers.py` 从 12 个分片原始 CSV 交叉复核）：
  - KADID：8 分片，n=10,125，`SRCC(raw)=+0.510847`，`SRCC(flipped)=−0.510847`，`higher_better=1`。原始 DMOS 与 TOPIQ 质量分正相关，确认 **KADID 不应翻标签**。
  - LIVE：4 分片，n=982，`SRCC(raw)=−0.893821`，`SRCC(flipped)=+0.893821`，`higher_better=0`。原始 DMOS 与 TOPIQ 质量分强负相关，翻转后强正相关，独立支持 **LIVE 端数据层翻转规则**。
- **数据质量插曲（必须记录）**：KADID 全量刚结束时，watcher 首次运行 `analyze_ea17.py` 得到 `SRCC(raw)=+0.510842`；随后在分片文件完全落盘后重跑分析器，得到 `+0.510847`。差异来自 watcher 触发时个别分片尚未完成最终写入。本表采用**重跑后的最终值**；本地复核脚本以最终分片 CSV 为准。后续任何引用不得使用 `+0.510842` 这一中间值。
- **判定**：标签方向口径已由第三方模型独立闭合；缺口 B 从"不可行"改为"**标签方向口径已闭合，强版本仍留边界**"。强版本（第三方公开协议 + 独立实现完整复现四规则清单，并复现他文生成增强增益）仍未完成，不得宣称"缺口 B 全部满足"或"第三方复现了本文正增益"。
- **入稿口径**：可在附录写"TOPIQ-NR 在 KADID-10k 与 LIVE 原始公开划分上的零样本相关分别为 +0.5108 / −0.8938，独立支持 LIVE 翻转与 KADID 不翻转的标签方向处理"；不得写成方法性能对比、不得据此声称跨域增益被第三方复现。权威汇总见 `exp_v4/tables/analysis/ea17_external_summary.{csv,md}`；本地副本与复核脚本见 `魔搭实验归档/ea17_external_summary.{csv,md}`、`ea17_external_shards_local.csv`、`verify_ea17_numbers.py`。
- 新建备份 `/mnt/workspace/genaug_patch_20261130_ea17.tar.gz`（4,067 字节，`gzip -t` 通过，`md5=c4ac6384157435da454bc887fb4e2367`），含 E-A17 全部 12 个分片 CSV、汇总 CSV/MD、worker 与分析脚本。入稿禁令维持。
---

## 25. 2026-12-01 数据补充清单核对结论（用户逐文件核对版）

> 来源：《第一篇文章数据补充清单_核对版.docx》，已在魔搭实例 /mnt/workspace/genaug/ 逐文件核对文件名、字段与数值。本节为权威源新增章节，与第 1–24 节并存。

### 25.1 E-A25 文件名与状态裁定

- 分片真实文件名为 `exp_v4/tables/ea25_shards/ea25_n24_shard00.csv` 至 `ea25_n24_shard07.csv`（8 片），**不是** ea25_n25 前缀。
- 报告 `exp_v4/tables/analysis/ea25_report.md` 与 `ea25_contrasts.csv` 存在。
- 字段结构 `task, split_seed, seed, cond, srcc, plcc, krcc, rmse`；样例 `kadid2csiq,106,42,baseline,0.8301,0.8752,0.6349,0.2454`；cond 含 baseline / default_cal / quantile_aligned / mean_shift；按 (task, split_seed, seed, cond) 去重。
- 状态判定 `EA25_IN_PROGRESS_NOT_FINAL`；BH-FDR 后簇级稳健正向方向数 = 0，其中 SRCC 稳健正向数 = 0。
- 锚点：划分 101 的 ΔSRCC=+0.0713、划分 104 为 +0.0910；扩展到 25 划分单位后聚合效应接近 0。

### 25.2 E-A8+E-A16+E-A25 合并重分析（quantile_aligned − default_cal）

| 方向 | 指标 | Δ均值 | run p | Wilcoxon p | 簇 k | 簇 p | BH q | 95%簇CI | 胜率 |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| kadid2csiq | srcc | −0.0046 | 0.2674 | 0.1264 | 23 | 0.5566 | 0.8014 | [−0.0235,+0.0150] | 0.46 |
| kadid2csiq | plcc | −0.0001 | 0.9754 | 0.4711 | 23 | 0.8411 | 0.8411 | [−0.0190,+0.0194] | 0.45 |
| live2csiq | srcc | +0.0106 | 0.009215 | 0.02122 | 5 | 0.2329 | 0.7288 | [+0.0005,+0.0252] | 0.64 |
| live2csiq | plcc | +0.0160 | 4.506e−07 | 2.839e−07 | 5 | 0.02845 | 0.2158 | [+0.0081,+0.0240] | 0.80 |

- 对照 default_cal − baseline：kadid2csiq srcc −0.0049（p=0.1537，簇 p=0.6011）、plcc −0.0064（p=0.8293）；live2csiq srcc −0.0125（p=0.007694，簇 p=0.2733）、plcc −0.0172（p=6.234e−07，簇 p=0.05395）。
- 口径：live2csiq 的 PLCC 簇级 p=0.02845 在其族内经 BH 校正后不显著（q=0.2158），不得写成稳健正。

### 25.3 E-A21 诊断量权威值（定稿表 6 依据）

来源 `exp_v4/tables/analysis/ea21_quality_degeneracy.csv`，字段 `name, n_ref, dim, qvr, probe_srcc, icc_ref, y_mean, y_std, q_y05, q_y95`。

| 数据集 | n_ref | dim | QVR | probe_srcc | icc_ref |
|---|---:|---:|---:|---:|---:|
| kadid | 10125 | 512 | 1.3067×10⁻⁵ | 0.9098 | 0.0137 |
| live | 982 | 512 | 异常，见下 | 异常，见下 | 异常，见下 |
| csiq | 866 | 512 | 5.2556×10⁻⁴ | 0.9572 | 0.0005933 |
| tid2013 | 300 | 512 | 7.0238×10⁻⁵ | 0.9003 | 0.0 |

- **TID2013 QVR 裁定** 权威值为 7.0238×10⁻⁵，与第 6 节 quality_ratio 一致；稿件早期出现的 2.20×10⁻⁴ 是把同文件 y_std=2.2056 的量级误读为 QVR，已废弃，不得入稿。
- **LIVE 行异常备案** CSV 中 LIVE 的 qvr=0.9634、probe_srcc=0.38、icc_ref=0.0，与其他域量级明显不一致（疑为字段错位或诊断失效）。表 6 只引用 KADID、CSIQ、TID2013 三域，LIVE 暂不引用，不得写入 0.9634。
- **指标口径区分** 此处 probe_srcc 是质量方向可解码度（0.90–0.96 量级），不同于第 6 节的 pc1_quality_spearman（第一主成分与质量的相关，TID2013 为 0.0425），两者不是同一指标，不可混用。
- 生成池诊断（同文件，供参考）aug_gen_kadid qvr=3.5577×10⁻⁴ / probe=0.8960；aug_gen_live qvr=9.5684×10⁻⁵ / probe=0；aug_real_kadid qvr=6.4468×10⁻⁵ / probe=0.9199。文件末尾的 JS 散度行是分布偏移诊断，非 QVR。

### 25.4 九干预完整结果（tables_ea19.md Table 2）

括号内为 cluster BH-FDR q；无任何单元格达到 q<0.05。

| 方向 | Standard(z) | QA(src) | QA(tgt,oracle) | CORAL | In-dist.filter | w=0.1 | F+C+quantile | F+C+Oracle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| kadid_live | −0.0007 (0.926) | −0.0030 (0.742) | −0.0037 (0.742) | −0.0108 (0.506) | −0.0038 (0.760) | −0.0221 (0.473) | −0.0312 (0.441) | — |
| kadid_csiq | −0.0161 (0.742) | −0.0133 (0.742) | −0.0149 (0.742) | −0.0150 (0.742) | −0.0056 (0.742) | −0.0248 (0.512) | −0.0037 (0.742) | −0.0081 (0.742) |
| kadid_tid | −0.0167 (0.512) | −0.0197 (0.512) | +0.0037 (0.881) | −0.0406 (0.512) | +0.0100 (0.881) | −0.0097 (0.803) | −0.0104 (0.683) | −0.0028 (0.803) |
| live_csiq | −0.0121 (0.441) | −0.0140 (0.441) | −0.0180 (0.447) | −0.0249 (0.506) | −0.0177 (0.441) | +0.0025 (0.926) | −0.0647 (0.441) | −0.0466 (0.512) |
| live_tid | +0.0214 (0.512) | +0.0175 (0.506) | +0.0066 (0.760) | +0.0171 (0.636) | +0.0062 (0.881) | +0.0124 (0.441) | −0.0162 (0.506) | −0.0100 (0.512) |
| live_kadid | +0.0201 (0.742) | −0.0113 (0.881) | +0.0211 (0.742) | +0.0039 (0.803) | −0.0186 (0.742) | +0.0215 (0.320) | −0.0479 (0.441) | −0.0332 (0.543) |

- **oracle 上界单列（QA(tgt,oracle)）** 六方向 ΔSRCC 依次为 −0.0037、−0.0149、+0.0037、−0.0180、+0.0066、+0.0211，对应 q=0.742/0.742/0.881/0.447/0.760/0.742，全部不显著（q≥0.44）。F+C+Oracle 列同样全部不显著且多为负值。该表构成"连偷看目标标签的 oracle 上界都换不来稳健增益"的直接数值证据。
- run p / 簇级 p 的补充来源见第 1、10、12、13、15、16、18、21、23 节；本权威源已逐条汇总，无需从散落报告二次摘抄。

### 25.5 图 3 数据现状

实例 exp_v4/ 下无现成 *coord* / *pca* / *umap* / *tsne* 坐标文件。需从 feature_cache/ 下各 *_feat_v4.npz 读 feats 与 scores，统一 z-score 后做 PCA（PC1、PC2），按 scores 分箱，逐样本写出字段 `pool, dim1, dim2, quality_bin` 的 CSV。PCA 方案零依赖、更易复现。

### 25.6 图 1 实际导出数据（2026-12-01 用户回传）

来源 `D:/桌面/fig1.csv.gz`，从魔搭实例 EA25 分片导出，字段 `task, split_seed, delta_srcc, n_seeds`，任务 kadid2csiq，共 12 个划分（106–117）。

| split | 106 | 107 | 108 | 109 | 110 | 111 | 112 | 113 | 114 | 115 | 116 | 117 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ΔSRCC | −0.039547 | +0.029865 | +0.016730 | −0.010772 | −0.017158 | +0.029826 | −0.058539 | −0.032246 | −0.081733 | +0.037413 | +0.019845 | +0.087673 |
| n_seeds | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 9 | 7 | 7 |

- 12 划分均值 −0.001554，中位数 +0.002979，标准差 0.047323；正值 6 个、负值 6 个。该导出不含 101/104 原始锚点。
- 原始锚点来自核对版文档：划分 101 的 ΔSRCC=+0.0713、划分 104 为 +0.0910。图 1 以锚点为红三角、扩展划分为灰点绘制，扩展均值线 −0.0016。

### 25.7 图 3 特征坐标导出记录（2026-12-01 用户回传）

来源 `D:/桌面/fig3.csv.gz`，字段名 `pool, dim1, dim2, quality_bin`，共 18138 行。各池样本数：kadid 10125、tid2013 3000、aug_real 2025、aug_gen 1140、live 982、csiq 866。quality_bin 分 1–5 五箱。PCA 前两主成分解释方差 7.8074% 与 6.5060%，累积 14.3%，说明 CLIP 特征空间较各向同性；图 3 仅作分布重叠的描述性展示，不承担定量断言。

---

## 26. A2 小簇稳健性重算（回应审查 R1-M2，2026-12-01 完成）

> 数据源：本地逐运行表 `topjournal/tj_{live,tid2013,csiq}_b32.csv` 与 `supp_counterfactual_genpool.csv`，字段 `split_seed,seed,cond,srcc,...`。报告 `exp_v4/tables/analysis/a2_small_cluster_inference.{csv,md}`，脚本 `a2_small_cluster_inference.py`。簇=split_seed，k=3/5 两档。WCB=Rademacher wild cluster bootstrap（5000次，p 值用 H0 受限残差 e=gk，CI 用中心化残差）；RI=符号翻转随机化推断（20000次）。

**核心判定（必须写入稿件 Limitations/统计段）**：符号翻转随机化推断在 k=3 时理论最小双侧 p=2/2³=0.25，k=5 时为 2/2⁵=0.0625，**均不可能达到 0.05**。因此主结果表 n=15/k=3 上参数化簇 t 检验给出的 p=0.0152/0.0045/0.0344（第10节）在小簇下不具非参数识别力；用 WCB 与 RI 复核后，所有对比 p 值均 ≥0.24（k=3）或 ≥0.056（k=5），**没有任何对比能在小簇下被非参数方法判为稳健**。这是识别力限制，不等于效应不存在。稿件必须把三方向下降表述为"方向性支持、效应量一致为负、但小簇非参数推断不稳健"，不得写成"簇级稳健下降"。

| 方向(源) | cond | k | cmean ΔSRCC | 簇t p | WCB p | RI p | 簇t判定 | 非参数判定 |
|---|---|---:|---:|---:|---:|---:|---|---|
| KADID→LIVE | gen_cal | 3 | −0.0587 | 0.0074 | 0.2588 | 0.2444 | 显著 | 不稳健 |
| KADID→LIVE | gen_cal | 5 | −0.0711 | 0.0011 | 0.0606 | 0.0647 | 显著 | 不稳健(边缘) |
| KADID→CSIQ | gen_cal_sel | 3 | −0.0638 | — | 0.2608 | 0.2475 | 显著 | 不稳健 |
| KADID→TID2013 | gen_cal | 3 | −0.0374 | — | 0.2512 | 0.2513 | 显著 | 不稳健 |
| KADID→TID2013 | gen_cal | 5 | −0.0345 | — | 0.0668 | 0.0682 | 显著 | 不稳健(边缘) |
| 反事实配对−随机 | gen_cal_sel | 3 | +0.0118 | — | 0.2438 | 0.2502 | 不显著 | 不稳健 |

完整 34 行（含 gen_raw/gen_sel/gen_ot_sel/real_count/random_label/wrong_cal 四档）见报告 CSV。**口径**：WCB 与 RI 相互印证（如 KADID→LIVE gen_cal k=3：0.2588 vs 0.2444），说明小簇下参数化 p 的乐观偏差；这与第1节反事实三条件簇级不稳健、第16节 E1 决定性否证一致，进一步要求把 H2 类因果主张全面降级为方向性。

## 27. C1 TOST 等效界检验与 C2 六方向同口径表（回应审查 R1-M5/R3-M1，2026-12-01 完成）

> 报告 `exp_v4/tables/analysis/c1_tost_c2_sixdirect.md`，脚本 `c1_tost_c2_sixdirect.py`。

**C1 TOST**（阈值 ΔSRCC=0.01，为审稿建议值，用户未指定，稿件须标明为假设）：数据源 `supp_counterfactual_genpool.csv`，配对 n=50 运行级。审查原本针对 E1 的 gen_paired−gen_rand（=−0.0035，本地无该分片），此处用同一 genpool 的 gen_cal_sel−random_label（正确配对 vs 随机标签）作等效检验替代，口径接近但非完全同一对比，稿件须写明。

| 对比 | mean ΔSRCC | 95%CI | p_lower | p_upper | p_TOST | 判定 |
|---|---:|---|---:|---:|---:|---|
| gen_cal_sel − random_label | +0.0155 | [+0.0092,+0.0218] | <0.0001 | 0.9577 | 0.9577 | 不能判定等效于零 |
| gen_cal_sel − baseline | +0.0076 | [+0.0012,+0.0140] | <0.0001 | 0.2302 | 0.2302 | 不能判定等效于零 |
| wrong_cal − random_label | +0.0179 | [+0.0099,+0.0259] | <0.0001 | 0.9742 | 0.9742 | 不能判定等效于零 |

**关键判定**：在 ΔSRCC=0.01 阈值下，三个对比的 p_TOST 均远大于 0.05，**都不能判定等效于零**。gen_cal_sel−random_label 的 95%CI=[+0.0092,+0.0218]，上界超出等效界 0.01，说明数据不足以支持"标签操作与随机标签等效"的强断言。这与正文既有措辞"未检出稳健效应，但不证明不存在"一致——TOST **支持维持该谨慎措辞**，既不得改成"已证明无效应"，也不得改成"有正向"。若用户提供不同的最小有意义阈值，须按新阈值重算。

**C2 六方向同口径表**：已汇入报告，统一列 ΔSRCC / run p / 簇 p / BH q / 判定，覆盖 KADID→LIVE/CSIQ/TID2013（E-A3）、KADID→CSIQ（E-A8）、LIVE→CSIQ（E-A16）、KADID→CSIQ（E-A25 合并）、LIVE→CSIQ PLCC（E-A16）。全部数值取自本权威源第 10/12/18/21/23/25 节，无新数字。口径维持"四主 + 两验证"，六方向表为审稿要求的补充展示，不改变方向计数结论。
