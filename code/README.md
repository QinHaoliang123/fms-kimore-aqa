# `code/` — evaluation pipeline

All scripts expect to be run from the repository root (`python code/<script>.py`) and read
the raw datasets only through the paths documented in the top-level `README.md`
(`FMS_SKEL_ROOT`, `FMS_SCORES`, `KIMORE_ROOT`). Derived caches go to `cache/`, results to
`results/`.

| File | Role |
|---|---|
| `joint_map.py` | 32-joint FMS and 25-joint KIMORE skeletons mapped to a common 17-joint layout (5 facial placeholders + 12 measured limb joints); validation of the mappings |
| `fms_dataset.py`, `kimore_dataset.py` | Dataset indexing, curation rules (usable recordings, poor/high labels), sequence normalisation |
| `fms_smoke.py`, `kimore_smoke.py` | Extract the 184-dim feature cache (`cache/*_features_v1.npz`); also run a non-reported smoke check |
| `build_seq_cache.py`, `build_fms12_cache.py` | Resampled (64, 17, 3) sequence cache and the 12-joint 139-dim feature variant used in the joint-layout ablation |
| `features.py` | Fixed-length feature extraction from normalised sequences |
| `splits.py` | Grouped k-fold / leave-one-subject-out splits (never random by frame); disjointness assertion |
| `metrics.py` | Spearman, MAE, RMSE, R², QWK, AUROC, bootstrap CIs |
| `exp_core.py` | Shared evaluation core: dataset registry, nested tuning (Ridge / HistGBR), metric bundle |
| `models_torch.py`, `models_sota.py` | SkeletonGCN, ST-GCN++, CTR-GCN, Temporal Transformer backbones |
| `make_split_manifests.py` | Writes `splits/folds.json` (realised 5-fold × 5-seed partitions) |
| `run_e1_tabular.py`, `run_extra_tabular.py` | E1 in-domain tabular baselines on FMS-front / KIMORE and on FMS-side |
| `run_deep.py` | E1 / E2 deep backbones (`e1` and `e2` subcommands) |
| `run_e2_tabular.py` | E2 zero-shot transfer for Ridge and HistGBR |
| `run_e3_adapt.py` | E3 few-shot adaptation (k = 1, 3, 5; none / linear / adapter / LoRA / full; `--draws 20` for the revised protocol) |
| `make_tt_ckpts.py` | Trains the additional Temporal Transformer checkpoints (seeds 5–19) needed for 20 draws |
| `e3_paired_diffs.py` | Paired same-draw differences vs. no adaptation with bootstrap 95 % intervals (Table 7 note) |
| `mean_predictor_infold.py` | Fold-internal mean predictor behind the Mean rows of Tables 2–3 |
| `run_train_fit.py` | In-sample training-subset ρ of the deep backbones under the same seeds, folds and early stopping (Table S2) |
| `run_k5_histgb.py` | k-shot HistGBR reference fitted on the same 20 draws |
| `features25.py`, `build_kimore25_cache.py`, `run_kimore25_e1.py` | KIMORE native 25-joint layout control, Ridge / HistGBR (part of Table S6) |
| `build_fms25_cache.py`, `v17_joint25.py`, `v17_joint25_ci.py` | Native 25-joint layout on both datasets (FMS 32 Azure Kinect joints mapped to the 25 Kinect v2 names): in-domain (Table S6) and cross-dataset transfer with subject-level bootstrap intervals (Table S9) |
| `v17_features.py`, `v17_featvars_runs.py` | Feature-representation variants and skeleton signal diagnostics (Table 8; Tables S18–S19) |
| `v17_itemfree.py`, `v17_itemfree_ci.py` | Item-free (within-item-centred) transfer of the primary model and its bootstrap intervals (Table 5; Table S17) |
| `v17_e3.py`, `v17_boot.py`, `v17_paired.py` | 20-draw adaptation study at 20 seeds, draw-level and subject-cluster bootstraps, HistGBR k-shot and joint references (Table 7; Table S12) |
| `v17_misc.py` | Occlusion 96-cell tests (Table S14), QWK binning (Table S4), exercise/family correlation and duration facts (Table S19) |
| `make_figures_v17.py` | Figures 1–4 of the reported manuscript (600 dpi) |
| `run_e6_attr_histgb.py`, `run_e6_attr.py` | E6 joint-occlusion and temporal-phase attribution for HistGBR (primary) and deep backbones (control) |
| `run_joint_layout_sens.py`, `run_sens12.py` | Joint-layout ablation (17 vs 12 joints; raw-rating target under the fixed-hyperparameter protocol of Table 9; results/joint_layout_sens.json backs the Table 7 row) |
| `stats_compare.py` | Paired Wilcoxon signed-rank tests with Holm correction |
| `summarize_results.py` | Assembles `results/tables.json` and `results/formal_results.md` |
| `run_deep_long.py` | Long-budget deep controls (64 frames, 60 epochs, augmentation): in-domain 5-fold runs, zero-shot source runs and the 20 full-source checkpoints `results/deep_long/long60/ckpt_tt_fms_front_s0..s19.pt` for the Temporal Transformer, and since repository v1.5.0 the same runs for SkeletonGCN and ST-GCN++ (`--models skelgcn,stgcnpp`) |
| `v26_repeat_probe.py`, `v26_repeat_probe_tt.py` | Repetition-level sensitivity check (Table S21): automated phase segmentation of each KIMORE recording into single repetitions, scored whole, segmented and equal five-way; HistGBR and the 20 long-budget checkpoints (`KIMORE_ROOT` selects the KIMORE root, `CACHE`/`results` are taken from the repository root) |
| `v26_s21_stats.py` | Recomputes every number in Table S21 from the archived prediction arrays (cells, bootstrap intervals, paired differences, QC counts); writes `results/v26_s21_stats.json` |
| `v29_forest_preds.py` | Figure 5 inputs: re-fits the Table 9 feature variants, the Table 7 joint-layout rows (HistGBR), the Table 10 alignment baselines and the Table 6 item-centred models under the published protocols, asserts each re-fit against the published aggregate values, and archives every prediction array in `results/v29_forest_arrays.npz` |
| `v29_factor_forest.py` | Figure 5: per-row in-domain and zero-shot Spearman ρ with 95% participant-cluster bootstrap intervals (5,000 resamples, seed 0); writes `results/v29_factor_forest.json` and `draft/figures/fig5.png` |
| `v29_long_control_gcn.py` | Long-budget control for SkeletonGCN and ST-GCN++ (repository v1.5.0): aggregates the in-domain, short-budget and zero-shot runs of all three backbones with partial item-controlled correlations into `results/v29_deep_long_gcn.json` (Tables 2–3, Table 5) |
| `v29_boot_gcn.py` | Participant-cluster bootstrap (5,000 resamples of target participants, seed-averaged predictions per cell) for the 18 long-budget zero-shot cells and their item-controlled partial correlations -> `results/v29_deep_long_gcn_boot.json` |
| `make_figures.py`, `make_supplementary.py` | Figures and supplementary tables of the earlier drafts (kept for reference; the reported Tables S1–S20 are assembled from the result JSONs above) |
| `fetch_kimore_kaggle.py` | Helper to download the public Kaggle KIMORE mirror |

Protocol constants for the deep runs (14 epochs, patience 4, batch 64, 15 % inner
validation) are defined at the top of `run_deep.py`; E3 draws use seeds
`2026 + 100*k + d` (`d = 0..19` in the revised protocol; the original run used `d = 0..4`).
