# Cross-Dataset Skeleton-Based Action Quality Assessment (FMS → KIMORE)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25629844.svg)](https://doi.org/10.5281/zenodo.25629844)

Code, split manifests and aggregate result tables for the manuscript:

> **Cross-Dataset Transfer of Skeleton-Based Action Quality Assessment in Physical Education and
> Rehabilitation: Transfer Degradation and the Limits of Low-Data Adaptation**
> Haoliang Qin (ORCID 0009-0001-8264-4824), Li Chen (corresponding author)
> College of Physical Education and Health, Wenzhou University, Wenzhou, Zhejiang, China

The study asks whether skeleton-based action quality assessment (AQA) survives a change of
recording context: from the Functional Movement Screen dataset (**FMS**, 45 healthy adults,
7 tests, expert 0–3 ratings, front and side views) to **KIMORE** (78 participants, 76 with usable recordings — healthy or
with low-back pain, Parkinson's disease or stroke — 5 exercises, clinical 0–50 score).
Both datasets are harmonised to 64 frames, 17 joints and matched binary quality thresholds;
all splits are by participant.

## Repository layout

| Path | Contents |
|---|---|
| `code/` | Data curation, joint mapping, features, models, experiments E1–E6, statistics and figure/supplementary builders (see `code/README.md`) |
| `splits/folds.json` | Realised subject-wise 5-fold × 5-seed partitions for FMS-front, FMS-side and KIMORE (held-out subjects per fold) |
| `results/tables.json` | All aggregate numbers behind Tables 2–6, Figures 1–4 and the abstract (assembled by `code/summarize_results.py`); Tables 7–8 and Tables S1–S20 are assembled from the result files below; Table S21 is in `results/v26_s21_stats.json`; Figure 5 is drawn from `results/v29_forest_arrays.npz` (`results/v29_factor_forest.json`) |
| `results/formal_results.md` | Human-readable summary of the same results |
| `results/stats_wilcoxon.json` | Paired Wilcoxon signed-rank tests + Holm correction over the 25 (seed, fold) Spearman values |
| `results/e3_adapt_tt.json` | Few-shot adaptation results (regimes, k = 1/3/5, 20 draws, Temporal Transformer backbone) |
| `results/e3_paired_diffs.json` | Paired (same-draw) differences of each adaptation regime vs. no adaptation, with bootstrap 95% intervals (20,000 resamples) |
| `results/mean_predictor_infold.json` | Fold-internal mean (constant) predictor behind the Mean rows of Tables 2–3 (ρ = 0, QWK = 0, AUROC = 0.5) |
| `results/train_fit.json` | In-sample training-subset ρ of the three deep backbones (Table S2) |
| `results/kimore25_e1.json` | KIMORE native 25-joint layout control, Ridge / HistGBR (part of Table S6) |
| `results/k5_histgb.json` | k-shot HistGBR reference fitted on the same 20 draws |
| `results/e6_attr_histgb.json`, `results/e6_attr_tt.json` | Joint-occlusion and temporal-phase attribution results (primary model / deep control) |
| `results/joint_layout_sens.json` | Joint-layout ablation (17 vs 12 joints) under the fixed-hyperparameter protocol with the raw-rating target (Table 7 row; corrected in the v0.29 revision, `code/run_joint_layout_sens.py`) |
| `results/v17_itemfree.json`, `results/v17_itemfree_ci.json` | Item-free transfer of the primary model and its subject-level bootstrap intervals (Table 5; Table S17) |
| `results/v17_featvars.json` | Feature-representation variants of the primary model (Table 8; Table S18) |
| `results/v17_sensor_diag.json`, `results/v17_diag_fms.json`, `results/v17_diag_kimore.json` | Skeleton signal diagnostics and recording-length summaries (Table S19; Section 2.2) |
| `results/v17_e3_preds.npz`, `results/v17_histgb_preds.npz`, `results/v17_tt_pool.npz` | Per-draw test-set predictions of the 20-draw adaptation study (deep regimes, k-shot and joint HistGBR references) and pooled backbone features |
| `results/v17_e3_records.json`, `results/v17_histgb_records.json` | Per-run records of the adaptation study (training size, selected probe penalty, fit time) |
| `results/v17_boot.json`, `results/v17_paired.json` | Draw-level and subject-cluster intervals of the adaptation study (Table 7; Table S12) and paired contrasts of the HistGBR references |
| `results/v17_misc.json` | Occlusion 96-cell correlation and permutation tests (Table S14), QWK binning (Table S4), exercise/family correlation and duration facts (Table S19) |
| `results/v17_healthy_ci.json` | Subject-cluster interval of the healthy-adults-only transfer check (Table S16) |
| `results/v17_joint25.json`, `results/v17_joint25_ci.json`, `results/v17_joint25_indomain_full.json`, `results/v17_joint25_oof_*.npz` | Native 25-joint layout: in-domain replication (Table S6) and cross-dataset transfer with intervals (Table S9); the FMS 25-joint features are rebuilt by `code/build_fms25_cache.py` |
| `results/v19_holm_adapt.json` | Wilcoxon signed-rank tests of the twelve paired adaptation comparisons (regime vs. no adaptation, same draw), raw and Holm-adjusted (`code/v19_holm.py`; Section 3.4) |
| `results/v19_uda.json`, `results/v19_uda_tune.json` | Label-free alignment baselines on the 184-dimensional feature vector — per-domain standardisation and CORAL — with the cached source-side tunings (`code/v19_uda.py`; Table 10) |
| `results/deep_long/long60/` | Long-budget deep controls (64 frames, 60 epochs, augmentation; no early stopping; `code/run_deep_long.py`; Table 5): the Temporal Transformer (`tt`: 25 × 5-fold in-domain runs per dataset, 15 zero-shot source runs, 20 full-source checkpoints `ckpt_tt_fms_front_s0..s19.pt`) and, from repository v1.5.0, SkeletonGCN and ST-GCN++ (`skelgcn`, `stgcnpp`: the same 25 + 15 runs and 15 full-source checkpoints each, `ckpt_skelgcn_*`, `ckpt_stgcnpp_*`) |
| `results/v20_long_control.json` | Summary of the long-budget in-domain and zero-shot runs (Table 5) |
| `results/v20_e1_summary.json`, `results/v20_oof_e1_*_tt.npz` | Full in-domain metric set and out-of-fold predictions of the long-budget control (Tables 2–3; Table S5) |
| `results/v20_e3_records.json`, `results/v20_e3_preds.npz` | Adaptation of the 20 long-budget source models (k = 1/3/5, 20 draws; for the deep regimes) |
| `results/v20_boot.json`, `results/v20_paired.json`, `results/v20_holm_adapt.json` | Draw-level and subject-cluster intervals, paired k-shot contrasts, and Wilcoxon/Holm tests of the long-budget adaptation study (Table 8; Table S12) |
| `results/v20_stats_wilcoxon.json` | E1 paired Wilcoxon + Holm comparisons with the long-budget Temporal Transformer out-of-fold predictions |
| `code/v26_repeat_probe.py`, `code/v26_repeat_probe_tt.py` | Repetition-level sensitivity check (Table S21): automated phase segmentation of each KIMORE recording into single repetitions, each resampled to 64 frames and scored; controls are the whole recording and an equal five-way cut. Feature + HistGBR (5 seeds, deterministic) and the 20 long-budget Temporal Transformer checkpoints |
| `results/v26_repeat_probe.json`, `results/v26_repeat_probe_tt.json` | As-run outputs of the two probes (the Temporal Transformer file summarises all 20 checkpoints) |
| `results/v26_repeat_probe_histgb_preds.npz`, `results/v26_repeat_probe_tt_preds.npz`, `results/v26_repeat_probe_qc.npy` | Per-recording predictions (whole / phase-segmented / equal five-way) and the segmentation QC (segment count, length CV, coverage) behind Table S21 |
| `code/v26_s21_stats.py`, `results/v26_s21_stats.json` | Deterministic recomputation of every number in Table S21 from the arrays above: cells, bootstrap intervals, paired differences, QC counts (seeds 0–4, the five models of Table 5) |
| `code/v29_forest_preds.py`, `results/v29_forest_arrays.npz` | Prediction arrays behind Figure 5: re-fits the Table 9 feature variants, the Table 7 joint-layout rows (HistGBR), the Table 10 alignment baselines and the Table 6 item-centred models under the published protocols, asserts each re-fit against the published aggregate values, and archives the 39 arrays used by the forest plot |
| `code/v29_factor_forest.py`, `results/v29_factor_forest.json` | Figure 5: per-row in-domain and zero-shot Spearman ρ with 95% participant-cluster bootstrap intervals (5,000 resamples, seed 0); writes `draft/figures/fig5.png` and the JSON with every point, interval and n |
| `code/v29_long_control_gcn.py`, `code/v29_boot_gcn.py`, `results/v29_deep_long_gcn.json`, `results/v29_deep_long_gcn_boot.json` | Long-budget control for SkeletonGCN and ST-GCN++ (repository v1.5.0): in-domain (5 seeds × 5 folds), short-budget and zero-shot cells of all three backbones with partial item-controlled correlations, and participant-cluster bootstrap intervals (5,000 resamples) of the seed-averaged zero-shot cells; source of the graph-network rows of Tables 2–3 and of the zero-shot rows of Table 5 |

Figures (Figure 1–4) are not stored here; `python code/make_figures_v17.py` regenerates the
four figures of the reported manuscript at 600 dpi from the JSON files above (`code/make_figures.py`
is kept for the earlier drafts).

## Data (not redistributed)

Both datasets are public but released under academic-use terms; raw recordings and derived
per-sample caches are **not** included in this repository.

| Dataset | Reference | Expected local layout (defaults) |
|---|---|---|
| FMS | Xing et al., *Sci. Data* 2022, 9, 103. https://doi.org/10.1038/s41597-022-01188-7 | `data/fms/Skeleton data/{Front,Side}` and `data/fms/Experts_score.json` (override with env `FMS_SKEL_ROOT`, `FMS_SCORES`) |
| KIMORE | Capecci et al., *IEEE Trans. Neural Syst. Rehabil. Eng.* 2019, 27, 1436–1448. https://doi.org/10.1109/TNSRE.2019.2923060 | `data/kimore/Kimore/{CG,GPP}/...` (override with env `KIMORE_ROOT`); `code/fetch_kimore_kaggle.py` downloads the public Kaggle mirror `dineshmanideep/kimore-dataset` (override output with `KIMORE_ZIP`) |

FMS-side is read from the `Side` folder of the same download; KIMORE recordings with no
usable skeleton or score are dropped by the curation rules in `code/fms_dataset.py` and
`code/kimore_dataset.py` (1811 FMS-front, 1807 FMS-side, 386 KIMORE recordings from
76 participants).

## Environment

Python 3.10+, CPU-only is sufficient for everything reported here (all runs used one
AMD Ryzen 7 5800H, 8 cores / 16 threads, 16 GB RAM, PyTorch 2.16 CPU build, NumPy,
scikit-learn, SciPy). `pip install -r requirements.txt`.

```bash
export FMS_SKEL_ROOT="/path/to/Skeleton data"   # PowerShell: $env:FMS_SKEL_ROOT="..."
export FMS_SCORES="/path/to/Experts_score.json"
export KIMORE_ROOT="/path/to/Kimore"
```

## Reproducing the pipeline

```bash
# 1. Caches (written to cache/, aligned row order; ~1-2 min per dataset)
python code/fms_smoke.py            # extracts cache/fms_features_v1.npz (184-dim features)
python code/kimore_smoke.py         # extracts cache/kimore_features_v1.npz
python code/build_seq_cache.py      # normalised (N, 64, 17, 3) sequences + metadata
python code/build_fms12_cache.py    # 12-limb-joint feature variant (139-dim)
python code/make_split_manifests.py # writes splits/folds.json

# 2. E1 — in-domain baselines, 5 seeds x 5 folds, nested tuning
python code/run_e1_tabular.py --workers 8          # Mean, Item-only, Feature+Ridge, Feature+HistGBR
python code/run_extra_tabular.py --workers 3       # same tabular baselines on FMS-side
python code/run_deep.py e1 --models tt,skelgcn,stgcnpp --workers 5 --threads 1

# 3. E2 — zero-shot cross-dataset transfer (full-source fit per model and seed)
python code/run_e2_tabular.py                      # Ridge / HistGBR, all 3x3 source->target pairs
python code/run_deep.py e2 --models tt --workers 5 --threads 1

# 4. E3 — few-shot adaptation on KIMORE (Temporal Transformer backbone, k = 1, 3, 5)
#    20 draws use checkpoints seeds 0..19; seeds 5..19 are trained by make_tt_ckpts.py
python code/make_tt_ckpts.py
python code/run_e3_adapt.py --model tt --draws 20 --workers 5 --threads 1
python code/e3_paired_diffs.py                     # -> results/e3_paired_diffs.json

# 4b. Added analyses in the revised manuscript (v1.1.0 of this repository)
python code/mean_predictor_infold.py               # -> results/mean_predictor_infold.json
python code/run_train_fit.py --models skelgcn,tt,stgcnpp --keys kimore,fms_front
python code/run_k5_histgb.py                       # -> results/k5_histgb.json
python code/build_kimore25_cache.py                # native 25-joint KIMORE features (needs KIMORE_ROOT)
python code/run_kimore25_e1.py --workers 6         # -> results/kimore25_e1.json

# 4c. Added analyses of the v0.17 revision (repository v1.2.0)
python code/v17_features.py                        # feature variants + diagnostics -> cache/*_featvars_v17.npz, results/v17_diag_*.json, v17_sensor_diag.json
python code/v17_featvars_runs.py                   # -> results/v17_featvars.json
python code/v17_itemfree.py                        # -> results/v17_itemfree.json
python code/v17_itemfree_ci.py                     # -> results/v17_itemfree_ci.json
python code/v17_e3.py --workers 5                  # needs results/ckpt seeds 0..19 -> results/v17_tt_pool.npz, v17_e3_preds.npz, v17_e3_records.json, v17_histgb_*.json/npz
python code/v17_boot.py                            # -> results/v17_boot.json      (reads the two prediction archives only)
python code/v17_paired.py                          # -> results/v17_paired.json    (reads the two prediction archives only)
python code/v17_misc.py                            # -> results/v17_misc.json      (also needs cache/*_qc_rows.json and cache/*_features_v1.npz)
python code/build_fms25_cache.py                   # FMS 32 -> 25 joints (needs FMS_SKEL_ROOT) -> cache/fms25_features_v1.npz
python code/v17_joint25.py --stage all --workers 7 # -> results/v17_joint25.json  (nested tuning; 250 fold fits)
python code/v17_joint25_ci.py                      # -> results/v17_joint25_ci.json
python code/make_figures_v17.py                    # -> draft/figures/fig1-4.png  (the four figures of the reported manuscript)

# 4e. Added analyses of the v0.20 revision (repository v1.4.0)
python code/run_deep_long.py e1 --models tt --seeds 0,1,2,3,4 --workers 4 --threads 2 --epochs 60 --tag long60
python code/run_deep_long.py e2 --models tt --sources fms_front,fms_side,kimore --seeds 0,1,2,3,4 --workers 4 --threads 2 --epochs 60 --tag long60
python code/run_deep_long.py e3src --models tt --sources fms_front --seeds 5,6,7,8,9,10,11,12,13,14,15,16,17,18,19 --workers 4 --threads 2 --epochs 60 --tag long60
python code/v20_e3_long.py --stage deep --workers 5        # -> results/v20_e3_preds.npz, v20_e3_records.json
python code/v20_boot.py                                    # -> results/v20_boot.json
python code/v20_holm.py                                    # -> results/v20_holm_adapt.json
python code/v20_paired.py                                  # -> results/v20_paired.json
python code/v20_long_control.py                            # -> results/v20_long_control.json
python code/v20_e1_metrics.py                              # -> results/v20_e1_summary.json, v20_oof_e1_*_tt.npz
OOF_E1_DIR=<path to v0.19 oof_e1_*.npz> python code/v20_stats_compare.py   # -> results/v20_stats_wilcoxon.json

# 4d. Added analyses of the v0.19 revision (repository v1.3.0)
python code/v19_holm.py                            # -> results/v19_holm_adapt.json (paired Wilcoxon + Holm over the 12 adaptation contrasts)
python code/v19_uda.py                             # -> results/v19_uda.json, v19_uda_tune.json (label-free per-domain standardisation and CORAL baselines)

# 4g. Long-budget control for the two graph backbones (repository v1.5.0)
python code/run_deep_long.py e1 --models skelgcn,stgcnpp --seeds 0,1,2,3,4 --workers 4 --threads 2 --epochs 60 --tag long60
python code/run_deep_long.py e2 --models skelgcn,stgcnpp --sources fms_front,fms_side,kimore --seeds 0,1,2,3,4 --workers 4 --threads 2 --epochs 60 --tag long60
python code/v29_long_control_gcn.py               # -> results/v29_deep_long_gcn.json
python code/v29_boot_gcn.py                       # -> results/v29_deep_long_gcn_boot.json (5,000-resample participant-cluster bootstrap of the seed-averaged zero-shot cells)

# 4f. Added analysis of the v0.29 revision (Figure 5; repository v1.4.1+)
python code/run_joint_layout_sens.py              # -> results/joint_layout_sens.json (raw-rating target; Table 7 row, 17 vs 12 joints)
python code/v29_forest_preds.py                   # -> results/v29_forest_arrays.npz (needs the feature caches and the archived OOF arrays)
python code/v29_factor_forest.py                  # -> results/v29_factor_forest.json, draft/figures/fig5.png

# 5. E6 — occlusion attribution (primary HistGBR; deep control Temporal Transformer)
python code/run_e6_attr_histgb.py --workers 5
python code/run_e6_attr.py --model tt --workers 5

# 6. Statistics, figures, supplementary tables
python code/stats_compare.py                       # -> results/stats_wilcoxon.json
python code/summarize_results.py --deep tt --attr histgb   # -> results/tables.json, formal_results.md
python code/make_figures.py --deep tt --attr histgb        # -> draft/figures/fig1-4.png (600 dpi)
python code/make_supplementary.py                  # -> draft/supplementary_v0.5.md (Tables S1-S7)
```

Notes
- E3 uses the checkpoints written by `run_deep.py e2` (`results/ckpt/{model}_fms_front_s{seed}.pt`); draws `d = 0..19` map to seeds `2026 + 100*k + d` checkpoints of the Temporal Transformer (seeds 0–4 from the original run, 5–19 from `make_tt_ckpts.py`).
- The mean predictor is summarised within folds (`mean_predictor_infold.py`); pooling constant predictions across folds reverses their rank order and produces spurious negative ρ / AUROC < 0.5.
- `run_e3_adapt.py` and `run_e6_attr.py` support `--model {tt,skelgcn,stgcnpp}`; the manuscript
  reports the Temporal Transformer because it is the strongest deep backbone.
- On CPU, keep `--threads 1` and run several worker processes; the deep E1/E2 runs take hours.
- CTR-GCN is ported in `code/models_sota.py` but its 5 × 5 sweep did not finish on CPU-only
  hardware and is therefore not reported; see the manuscript (Sections 3.4 and 5.2).

## Protocol in one paragraph

Features: 184-dim fixed-length descriptor per recording from the normalised 17-joint
sequence (`code/features.py`). Tabular baselines: Mean, Item-only, Feature+Ridge,
Feature+HistGBR with nested tuning (Ridge α over 9 values, HistGBR 12 sampled configs,
3 inner subject-wise folds). Deep backbones: SkeletonGCN, ST-GCN++ and a 2-layer
Temporal Transformer on 32-frame inputs (AdamW, lr 1e-3, weight decay 1e-4, batch 64,
L1 loss on [0, 1] scores, 14 epochs, patience 4, 15 % of training subjects for inner
validation). Metrics: Spearman ρ (primary), MAE, RMSE, R², QWK, AUROC under the
poor and high tails; 95 % subject-level bootstrap CIs; paired Wilcoxon signed-rank tests
with Holm correction over the 25 (seed, fold) Spearman values. E3 draws k target
participants per draw (20 draws per cell) and reports paired differences against no
adaptation with bootstrap intervals over draws. The mean predictor is evaluated within
folds (constant within a fold; no pool-across-folds aggregation).

## Headline numbers (see `results/formal_results.md` for all tables)

| Setting | Result |
|---|---|
| In-domain best (Feature+HistGBR) | FMS-front ρ = 0.362 (AUROC 0.740); KIMORE ρ = 0.680 (AUROC 0.889) |
| Deep backbones in-domain (long-budget control, Table 5) | SkeletonGCN 0.267 (FMS-front) / 0.389 (KIMORE); ST-GCN++ 0.273 / 0.395; Temporal Transformer 0.216 / 0.649; the short-budget values of the two graph networks (0.063–0.123) are retained in Supplementary Table S25 |
| Deep backbones zero-shot (long-budget control, Table 5) | 18 cells, per-seed means −0.048 to 0.226 (largest: SkeletonGCN FMS-front → KIMORE); with the five seeds averaged the participant-cluster interval lies wholly above zero in 10 cells and wholly below zero in 1 (ST-GCN++ KIMORE → FMS-side, −0.079) |
| Zero-shot cross-dataset (HistGBR) | FMS→KIMORE ρ = −0.123 (AUROC 0.467); KIMORE→FMS ρ = −0.057 (AUROC 0.494) |
| Few-shot adaptation, k = 5 (long-budget Temporal Transformer, 20 draws) | No adaptation −0.041; linear probe (65 parameters) 0.273; full fine-tuning 0.331; in-domain level of the backbone 0.649; all twelve regime–k contrasts Holm-significant |
| k-shot HistGBR reference (20 draws) | ρ = 0.017 / 0.146 / 0.264 for k = 1 / 3 / 5 (same participants as E3) |
| Deep backbones in-sample fit (Table S2) | Short-budget training-subset ρ 0.09–0.34 across the six backbone–dataset cells; long-budget SkeletonGCN 0.394 (FMS-front) / 0.509 (KIMORE), ST-GCN++ 0.511 / 0.584, Temporal Transformer 0.462 / 0.795 |
| Native 25-joint layout, in-domain (Table S6) | KIMORE Ridge 0.599, HistGBR 0.653 (vs. 0.608 / 0.680 on the 17-joint layout); FMS-front / FMS-side HistGBR 0.313 / 0.238 (vs. 0.362 / 0.262) |
| Native 25-joint layout, transfer (Table S9) | Every cross-dataset cell of the primary model within 0.07 ρ of its 17-joint counterpart (largest absolute value 0.169); within-FMS views +0.169 / +0.142 |
| Item-free transfer (Table 5) | In-domain 0.339 (FMS-front) / 0.646 (KIMORE); transfer −0.071 / −0.076 (FMS → KIMORE), +0.111 / +0.138 (KIMORE → FMS) |
| Attribution agreement across domains | Primary HistGBR: ρ_attr = −0.147, J@5 = 0.25; Temporal Transformer control: ρ_attr = 0.319 ± 0.219 |
| Occlusion profile agreement (Table S14) | Pooled 96-cell ρ = +0.277; joint-label permutation p = 0.27; cell-level permutation p = 0.006 |
| Temporal aggregation check (Table S21, QC subset n = 260) | HistGBR −0.187 → −0.089 (Δ +0.098 [0.038, 0.164]); long-budget Temporal Transformer 0.010 → 0.015 (Δ +0.004 [−0.019, 0.027]) |
| Factor forest (Figure 5, 20 rows) | In-domain ρ 0.287–0.749; zero-shot −0.307 to +0.109; no zero-shot interval wholly above zero, eight wholly below; joint layout 17 → 12 joints: 0.354 / −0.122 → 0.324 / +0.025 |

## Citation

If you use this code, the split manifests or the result tables, please cite the manuscript and the
archived release:

> Qin, H.; Chen, L. *Code, split manifests and result tables for: Cross-Dataset Transfer of
> Skeleton-Based Action Quality Assessment in Physical Education and Rehabilitation: Transfer
> Degradation and the Limits of Low-Data Adaptation* (v1.5.0) [Computer software].
> Zenodo, 2026. https://doi.org/10.5281/zenodo.25629844

The concept DOI above (https://doi.org/10.5281/zenodo.25629844) always resolves to the newest
archived version; release `v1.0.0` is also archived under its version DOI
https://doi.org/10.5281/zenodo.25629845, and release `v1.5.0` under its version DOI
https://doi.org/10.5281/zenodo.25745950. Machine-readable citation metadata are in `CITATION.cff`.

## License and contact

Code and result files are released under the MIT License (see `LICENSE`). If you use these
resources, please cite the manuscript above. Questions: Haoliang Qin (19817571675@163.com)
or Li Chen (13806542790@163.com).
