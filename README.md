# Cross-Dataset Skeleton-Based Action Quality Assessment (FMS → KIMORE)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25629845.svg)](https://doi.org/10.5281/zenodo.25629845)

Code, split manifests and aggregate result tables for the manuscript:

> **Cross-Dataset Transfer of Skeleton-Based Action Quality Assessment from Functional Movement
> Screening to Physical Rehabilitation: Transfer Degradation and Low-Data Adaptation**
> Haoliang Qin, Li Chen (corresponding author)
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
| `results/tables.json` | All aggregate numbers behind Tables 2–6, Figures 1–4 and the abstract (assembled by `code/summarize_results.py`) |
| `results/formal_results.md` | Human-readable summary of the same results |
| `results/stats_wilcoxon.json` | Paired Wilcoxon signed-rank tests + Holm correction over the 25 (seed, fold) Spearman values |
| `results/e3_adapt_tt.json` | Few-shot adaptation results (regimes, k = 1/3/5, 5 draws) |
| `results/e6_attr_histgb.json`, `results/e6_attr_tt.json` | Joint-occlusion and temporal-phase attribution results (primary model / deep control) |
| `results/joint_layout_sens.json` | Joint-layout ablation (17 vs 12 joints) |

Figures (Figure 1–4) are not stored here; `python code/make_figures.py` regenerates them at
600 dpi from the JSON files above.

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
python code/run_e3_adapt.py --model tt --workers 5 --threads 1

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
- E3 uses the checkpoints written by `run_deep.py e2` (`results/ckpt/{model}_fms_front_s{seed}.pt`).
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
with Holm correction over the 25 (seed, fold) Spearman values.

## Headline numbers (see `results/formal_results.md` for all tables)

| Setting | Result |
|---|---|
| In-domain best (Feature+HistGBR) | FMS-front ρ = 0.362 (AUROC 0.740); KIMORE ρ = 0.680 (AUROC 0.889) |
| Deep backbones in-domain | Temporal Transformer 0.085 (FMS) / 0.253 (KIMORE); SkeletonGCN and ST-GCN++ weaker |
| Zero-shot cross-dataset (HistGBR) | FMS→KIMORE ρ = −0.123 (AUROC 0.467); KIMORE→FMS ρ = −0.057 (AUROC 0.494) |
| Few-shot adaptation, k = 5 (Temporal Transformer) | Linear probe (65 parameters) raises ρ from 0.137 to 0.309; full fine-tuning 0.301 |
| Attribution agreement across domains | Primary HistGBR: ρ_attr = −0.147, J@5 = 0.25; Temporal Transformer control: ρ_attr = 0.319 ± 0.219 |

## Citation

If you use this code, the split manifests or the result tables, please cite the manuscript and the
archived release:

> Qin, H.; Chen, L. *Code, split manifests and result tables for: Cross-Dataset Transfer of
> Skeleton-Based Action Quality Assessment from Functional Movement Screening to Physical
> Rehabilitation: Transfer Degradation and Low-Data Adaptation* (v1.0.0) [Computer software].
> Zenodo, 2026. https://doi.org/10.5281/zenodo.25629845

The DOI above is the version DOI of release `v1.0.0`; all versions share the concept DOI
https://doi.org/10.5281/zenodo.25629844. Machine-readable citation metadata are in `CITATION.cff`.

## License and contact

Code and result files are released under the MIT License (see `LICENSE`). If you use these
resources, please cite the manuscript above. Questions: Haoliang Qin (19817571675@163.com)
or Li Chen (13806542790@163.com).
