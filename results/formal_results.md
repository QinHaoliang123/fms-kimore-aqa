# 正式实验结果（自动汇总：`code/summarize_results.py`）
- 生成时间：2026-12-25T17:13:36；数据：FMS-front n=1811、FMS-side n=1807、KIMORE n=386。

## Table 2. FMS-front in-domain (5-fold subject CV, mean ± sd over 5 seeds)

| Method | Spearman ρ | MAE | QWK | AUROC(poor) |
|---|---|---|---|---|
| Mean predictor | 0.000 ± 0.000 | 0.304 ± 0.003 | 0.000 ± 0.000 | 0.500 ± 0.000 |
| Item-only | 0.295 ± 0.009 | 0.356 ± 0.002 | 0.000 ± 0.000 | 0.721 ± 0.009 |
| Feature + Ridge | 0.209 ± 0.014 | 0.356 ± 0.006 | 0.019 ± 0.019 | 0.669 ± 0.014 |
| Feature + HistGBR | 0.362 ± 0.027 | 0.333 ± 0.007 | 0.264 ± 0.026 | 0.740 ± 0.021 |
| SkeletonGCN | 0.063 ± 0.036 | 0.459 ± 0.113 | -0.038 ± 0.061 | 0.565 ± 0.032 |
| ST-GCN++ | 0.114 ± 0.060 | 0.617 ± 0.199 | 0.057 ± 0.062 | 0.576 ± 0.045 |
| Temporal Transformer | 0.085 ± 0.082 | 0.374 ± 0.034 | 0.017 ± 0.027 | 0.574 ± 0.079 |

- Mean predictor 行为折内口径（`results/mean_predictor_infold.json`）：常数预测在折间汇总排序时反向，故读作无信号参照（ρ = 0、QWK = 0、AUROC = 0.5）。

## Table 3. KIMORE in-domain (5-fold subject CV, mean ± sd over 5 seeds)

| Method | Spearman ρ | MAE | QWK | AUROC(poor) |
|---|---|---|---|---|
| Mean predictor | 0.000 ± 0.000 | 8.653 ± 0.075 | 0.000 ± 0.000 | 0.500 ± 0.000 |
| Item-only | 0.107 ± 0.034 | 8.435 ± 0.060 | 0.052 ± 0.013 | 0.566 ± 0.019 |
| Feature + Ridge | 0.608 ± 0.014 | 6.461 ± 0.148 | 0.552 ± 0.027 | 0.845 ± 0.020 |
| Feature + HistGBR | 0.680 ± 0.029 | 5.751 ± 0.199 | 0.638 ± 0.025 | 0.889 ± 0.011 |
| SkeletonGCN | 0.123 ± 0.083 | 16.678 ± 3.675 | 0.038 ± 0.049 | 0.555 ± 0.054 |
| ST-GCN++ | -0.025 ± 0.077 | 32.785 ± 8.337 | -0.005 ± 0.022 | 0.473 ± 0.063 |
| Temporal Transformer | 0.253 ± 0.029 | 10.112 ± 2.462 | 0.159 ± 0.014 | 0.593 ± 0.046 |

- Mean predictor 行为折内口径（`results/mean_predictor_infold.json`）：常数预测在折间汇总排序时反向，故读作无信号参照（ρ = 0、QWK = 0、AUROC = 0.5）。

- Table 4 主模型（两库 in-domain ρ 的均值最高）：**Feature + HistGBR**（均值 0.521）。

## Table 4. 跨库零样本（ρ [95% CI] (AUROC poor)；对角=库内 5 折 OOF，非对角=源域全量训练零样本）

| Train → Test | FMS-front | FMS-side | KIMORE |
|---|---|---|---|
| FMS-front | 0.392 [0.313, 0.461] (0.762) | 0.178 [0.116, 0.246] (0.537) | -0.123 [-0.229, -0.013] (0.467) |
| FMS-side | 0.192 [0.122, 0.261] (0.665) | 0.289 [0.221, 0.357] (0.705) | -0.032 [-0.149, 0.090] (0.561) |
| KIMORE | -0.057 [-0.118, -0.000] (0.494) | -0.039 [-0.119, 0.034] (0.486) | 0.713 [0.631, 0.775] (0.904) |

- FMS→KIMORE 落差：ρ 0.362 → -0.123（−134.0%）；AUROC 0.740 → 0.467（−0.274）。
- KIMORE→FMS 落差：ρ 0.680 → -0.057（−108.4%）；AUROC 0.889 → 0.494（−0.394）。

## Table 5. 因素消融（Feature + HistGBR）

| Factor | Setting | ρ (in-domain) | ρ (cross-domain) | AUROC (cross) |
|---|---|---|---|---|
| Joint layout | 17 joints / 12 limb joints | FMS 0.353 / 0.324; KIM 0.684 / 0.660 | -0.062 / 0.025 | 0.470 / 0.550 |
| View (FMS source) | Front / Side | 0.392 / 0.289 (FMS OOF) | -0.123 / -0.032 | 0.467 / 0.561 |
| Cohort (KIMORE) | CG / GPP | CG 0.531 / GPP 0.621 | CG -0.197 / GPP -0.011 | CG 0.491* / GPP 0.480 |
| Subgroup (KIMORE) | 5 subgroups (2 unstable: Expert, NotExpert) | 0.400–0.670 (range) | -0.279–0.127 (range) | 0.136–0.547 (range; 2 unstable*) |
| Participant sex | Women / Men | F 0.727 / M 0.698 | F -0.146 / M -0.109 | F 0.445 / M 0.487 |
| Movement family | FMS 7 families / KIMORE 5 exercises | FMS 0.162–0.453; KIM 0.580–0.749 | KIM -0.307–0.109; FMS(←KIM) -0.120–0.148 | KIM 0.378–0.667; FMS(←KIM) 0.423–0.584 |
| Item layer | FMS 15 items / KIMORE 5 exercises | FMS -0.112–0.503; KIM 0.580–0.749 | FMS(←KIM) -0.166–0.165; KIM -0.307–0.109 | FMS(←KIM) 0.286–0.642; KIM 0.378–0.667 |
| Binarisation threshold | poor (lower tail) / high (upper tail) | ρ same (0.713); AUROC 0.904 / 0.811 | ρ same (-0.123) | 0.467 / 0.419 |

### 因素跨度（|Δ|，自动排序）

- item_rho_in_fms: 0.615
- family_rho_cross_kim: 0.416
- subgroup_rho_cross: 0.405
- item_rho_cross_fms: 0.331
- family_rho_in_fms: 0.291
- family_auc_cross_kim: 0.289
- subgroup_rho_in: 0.270
- family_rho_cross_fms: 0.268
- cohort_rho_cross: 0.186
- family_rho_in_kim: 0.169
- view_rho_in: 0.103
- view_auc_cross: 0.094
- threshold_auc_in_kim: 0.093
- view_rho_cross: 0.091
- cohort_rho_in: 0.090
- joint_layout_rho_cross: 0.087
- joint_layout_auc_cross: 0.080
- threshold_auc_cross_fms_kim: 0.048
- sex_auc_cross: 0.042
- sex_rho_cross: 0.037
- sex_rho_in: 0.029
- joint_layout_rho_in_fms: 0.029
- joint_layout_rho_in_kim: 0.024
- cohort_auc_cross: 0.011
- subgroup_auc_cross: nan

#### Table 5 明细

- **joint_layout** (fixed-protocol sensitivity, HistGBR): {"fms_17": {"rho": 0.353, "rho_sd": 0.018, "auc": 0.734, "auc_sd": 0.022}, "fms_12": {"rho": 0.324, "rho_sd": 0.028, "auc": 0.728, "auc_sd": 0.026}, "kim_17": {"rho": 0.684, "rho_sd": 0.028, "auc": 0.891, "auc_sd": 0.01}, "kim_12": {"rho": 0.66, "rho_sd": 0.037, "auc": 0.899, "auc_sd": 0.012}, "cross_17": {"rho": -0.062, "rho_sd": 0.0, "auc": 0.47, "auc_sd": 0.0}, "cross_12": {"rho": 0.025, "rho_sd": 0.0, "auc": 0.55, "auc_sd": 0.0}}
- **view**:
  - front_in: n=1811 rho=0.392 auc=0.762 prev=0.14
  - side_in: n=1807 rho=0.289 auc=0.705 prev=0.14
  - front_cross: n=386 rho=-0.123 auc=0.467 prev=0.13
  - side_cross: n=386 rho=-0.032 auc=0.561 prev=0.13
- **cohort**:
  - in/CG: n=216 rho=0.531 auc=0.904 prev=0.01 *unstable
  - in/GPP: n=170 rho=0.621 auc=0.817 prev=0.28
  - cross/CG: n=216 rho=-0.197 auc=0.491 prev=0.01 *unstable
  - cross/GPP: n=170 rho=-0.011 auc=0.480 prev=0.28
- **subgroup**:
  - in/Expert: n=79 rho=0.515 auc=nan prev=0.00 *unstable
  - in/NotExpert: n=137 rho=0.551 auc=0.915 prev=0.01 *unstable
  - in/BackPain: n=39 rho=0.535 auc=0.850 prev=0.10
  - in/Parkinson: n=81 rho=0.670 auc=0.797 prev=0.40
  - in/Stroke: n=50 rho=0.400 auc=0.770 prev=0.24
  - cross/Expert: n=79 rho=-0.279 auc=nan prev=0.00 *unstable
  - cross/NotExpert: n=137 rho=-0.172 auc=0.470 prev=0.01 *unstable
  - cross/BackPain: n=39 rho=-0.242 auc=0.136 prev=0.10
  - cross/Parkinson: n=81 rho=0.127 auc=0.547 prev=0.40
  - cross/Stroke: n=50 rho=-0.047 auc=0.467 prev=0.24
- **sex_kimore**:
  - in/F: n=188 rho=0.727 auc=0.911 prev=0.15
  - in/M: n=198 rho=0.698 auc=0.895 prev=0.11
  - cross/F: n=188 rho=-0.146 auc=0.445 prev=0.15
  - cross/M: n=198 rho=-0.109 auc=0.487 prev=0.11
- **sex_fms**:
  - in/F: n=839 rho=0.400 auc=0.734 prev=0.13
  - in/M: n=972 rho=0.387 auc=0.781 prev=0.15
- **family**:
  - fms_in/active_straight_leg_raise: n=270 rho=0.453 auc=0.705 prev=0.08 *unstable
  - fms_in/deep_squat: n=269 rho=0.375 auc=0.739 prev=0.28
  - fms_in/hurdle_step: n=270 rho=0.310 auc=0.627 prev=0.18
  - fms_in/inline_lunge: n=270 rho=0.291 auc=0.911 prev=0.03 *unstable
  - fms_in/rotary_stability: n=505 rho=0.224 auc=0.791 prev=0.09 *unstable
  - fms_in/shoulder_mobility: n=90 rho=0.300 auc=0.653 prev=0.51
  - fms_in/trunk_stability_pushup: n=137 rho=0.162 auc=0.733 prev=0.07 *unstable
  - kim_in/Es1: n=79 rho=0.580 auc=0.982 prev=0.04 *unstable
  - kim_in/Es2: n=78 rho=0.709 auc=0.899 prev=0.23
  - kim_in/Es3: n=75 rho=0.687 auc=0.884 prev=0.08 *unstable
  - kim_in/Es4: n=78 rho=0.702 auc=0.841 prev=0.14
  - kim_in/Es5: n=76 rho=0.749 auc=0.910 prev=0.16
  - kim_cross/Es1: n=79 rho=-0.091 auc=0.504 prev=0.04 *unstable
  - kim_cross/Es2: n=78 rho=-0.195 auc=0.442 prev=0.23
  - kim_cross/Es3: n=75 rho=-0.071 auc=0.667 prev=0.08 *unstable
  - kim_cross/Es4: n=78 rho=0.109 auc=0.649 prev=0.14
  - kim_cross/Es5: n=76 rho=-0.307 auc=0.378 prev=0.16
  - fms_cross/active_straight_leg_raise: n=270 rho=0.093 auc=0.462 prev=0.08 *unstable
  - fms_cross/deep_squat: n=269 rho=-0.039 auc=0.515 prev=0.28
  - fms_cross/hurdle_step: n=270 rho=-0.003 auc=0.453 prev=0.18
  - fms_cross/inline_lunge: n=270 rho=-0.120 auc=0.423 prev=0.03 *unstable
  - fms_cross/rotary_stability: n=505 rho=0.062 auc=0.584 prev=0.09 *unstable
  - fms_cross/shoulder_mobility: n=90 rho=0.148 auc=0.578 prev=0.51
  - fms_cross/trunk_stability_pushup: n=137 rho=-0.068 auc=0.517 prev=0.07 *unstable
- **item**:
  - fms_in/m01: n=134 rho=0.304 auc=0.686 prev=0.13
  - fms_in/m02: n=135 rho=0.503 auc=0.805 prev=0.42
  - fms_in/m03: n=135 rho=0.277 auc=0.552 prev=0.27
  - fms_in/m04: n=135 rho=0.239 auc=0.629 prev=0.10 *unstable
  - fms_in/m05: n=135 rho=0.438 auc=0.890 prev=0.05 *unstable
  - fms_in/m06: n=135 rho=0.096 auc=nan prev=0.00 *unstable
  - fms_in/m07: n=45 rho=0.271 auc=0.646 prev=0.58
  - fms_in/m08: n=45 rho=0.311 auc=0.662 prev=0.44
  - fms_in/m09: n=135 rho=0.442 auc=0.620 prev=0.07 *unstable
  - fms_in/m10: n=135 rho=0.465 auc=0.778 prev=0.09 *unstable
  - fms_in/m11: n=137 rho=0.162 auc=0.733 prev=0.07 *unstable
  - fms_in/m12: n=125 rho=0.115 auc=nan prev=0.00 *unstable
  - fms_in/m13: n=117 rho=-0.089 auc=nan prev=0.00 *unstable
  - fms_in/m14: n=130 rho=-0.112 auc=0.369 prev=0.07 *unstable
  - fms_in/m15: n=133 rho=0.299 auc=0.750 prev=0.26
  - fms_cross/m01: n=134 rho=0.143 auc=0.642 prev=0.13
  - fms_cross/m02: n=135 rho=-0.038 auc=0.529 prev=0.42
  - fms_cross/m03: n=135 rho=0.036 auc=0.546 prev=0.27
  - fms_cross/m04: n=135 rho=0.048 auc=0.400 prev=0.10 *unstable
  - fms_cross/m05: n=135 rho=-0.141 auc=0.559 prev=0.05 *unstable
  - fms_cross/m06: n=135 rho=-0.094 auc=nan prev=0.00 *unstable
  - fms_cross/m07: n=45 rho=0.165 auc=0.593 prev=0.58
  - fms_cross/m08: n=45 rho=0.120 auc=0.558 prev=0.44
  - fms_cross/m09: n=135 rho=0.080 auc=0.286 prev=0.07 *unstable
  - fms_cross/m10: n=135 rho=0.104 auc=0.593 prev=0.09 *unstable
  - fms_cross/m11: n=137 rho=-0.068 auc=0.517 prev=0.07 *unstable
  - fms_cross/m12: n=125 rho=-0.025 auc=nan prev=0.00 *unstable
  - fms_cross/m13: n=117 rho=-0.166 auc=nan prev=0.00 *unstable
  - fms_cross/m14: n=130 rho=-0.043 auc=0.444 prev=0.07 *unstable
  - fms_cross/m15: n=133 rho=-0.021 auc=0.469 prev=0.26
  - kim_in/Es1: n=79 rho=0.580 auc=0.982 prev=0.04 *unstable
  - kim_in/Es2: n=78 rho=0.709 auc=0.899 prev=0.23
  - kim_in/Es3: n=75 rho=0.687 auc=0.884 prev=0.08 *unstable
  - kim_in/Es4: n=78 rho=0.702 auc=0.841 prev=0.14
  - kim_in/Es5: n=76 rho=0.749 auc=0.910 prev=0.16
  - kim_cross/Es1: n=79 rho=-0.091 auc=0.504 prev=0.04 *unstable
  - kim_cross/Es2: n=78 rho=-0.195 auc=0.442 prev=0.23
  - kim_cross/Es3: n=75 rho=-0.071 auc=0.667 prev=0.08 *unstable
  - kim_cross/Es4: n=78 rho=0.109 auc=0.649 prev=0.14
  - kim_cross/Es5: n=76 rho=-0.307 auc=0.378 prev=0.16
- **threshold**:

## Table 6. 少样本适配（主干 Temporal Transformer，KIMORE 目标域，20 次抽样）

| Regime | k | Trainable params | Ratio | Time (s) | ρ | AUROC |
|---|---|---|---|---|---|---|
| No adaptation | 1 | 0 | 0% | 0.0 | 0.110 ± 0.115 | 0.561 ± 0.040 |
| No adaptation | 3 | 0 | 0% | 0.0 | 0.113 ± 0.117 | 0.559 ± 0.043 |
| No adaptation | 5 | 0 | 0% | 0.0 | 0.115 ± 0.113 | 0.565 ± 0.045 |

- 参考：同一 FMS 模型在全量 KIMORE 上的零样本 ρ=0.175、AUROC=0.569（Table 4 非对角）；无适配行为同一抽样下 held-out 补集的均值。

| linear | 1 | 65 | 0.1% | 0.1 | -0.006 ± 0.142 | 0.495 ± 0.059 |
| linear | 3 | 65 | 0.1% | 0.1 | 0.084 ± 0.147 | 0.551 ± 0.074 |
| linear | 5 | 65 | 0.1% | 0.0 | 0.219 ± 0.139 | 0.614 ± 0.072 |
| adapter | 1 | 8320 | 11.2% | 1.2 | 0.146 ± 0.101 | 0.566 ± 0.036 |
| adapter | 3 | 8320 | 11.2% | 1.3 | 0.134 ± 0.111 | 0.559 ± 0.036 |
| adapter | 5 | 8320 | 11.2% | 0.7 | 0.171 ± 0.133 | 0.571 ± 0.055 |
| lora | 1 | 6664 | 8.9% | 0.5 | 0.133 ± 0.108 | 0.567 ± 0.036 |
| lora | 3 | 6664 | 8.9% | 0.7 | 0.142 ± 0.111 | 0.568 ± 0.046 |
| lora | 5 | 6664 | 8.9% | 0.9 | 0.161 ± 0.112 | 0.573 ± 0.041 |
| full | 1 | 74561 | 100.0% | 0.6 | 0.118 ± 0.165 | 0.550 ± 0.051 |
| full | 3 | 74561 | 100.0% | 0.9 | 0.115 ± 0.139 | 0.558 ± 0.052 |
| full | 5 | 74561 | 100.0% | 1.1 | 0.231 ± 0.120 | 0.584 ± 0.046 |

- 配对差值（同 draw，对 no adaptation，bootstrap 95% 区间）：`results/e3_paired_diffs.json`。

## E6 归因（主模型 Feature + HistGBR）

- 本域模型跨域一致性（12 肢体关节敏感度向量）：ρ_attr = -0.147 (sd 0.000, per-seed [-0.147, -0.147, -0.147, -0.147, -0.147]), J@5 = 0.25
- 同一 FMS 模型在两域数据上的归因一致性：ρ = 0.720, J@5 = 0.67
- top5 FMS: ['r_knee', 'r_wrist', 'l_elbow', 'l_ankle', 'r_ankle']; top5 KIMORE: ['l_wrist', 'r_wrist', 'l_elbow', 'l_knee', 'r_elbow']; 共有: ['l_elbow', 'r_wrist']
- FMS 12 关节敏感度（均值，0–1 分单位）：l_shoulder=0.0268, r_shoulder=0.0312, l_elbow=0.0445, r_elbow=0.0329, l_wrist=0.0291, r_wrist=0.0515, l_hip=0.0287, r_hip=0.0332, l_knee=0.0361, r_knee=0.0614, l_ankle=0.0407, r_ankle=0.0377
- KIMORE 12 关节敏感度（均值）：l_shoulder=0.0615, r_shoulder=0.0383, l_elbow=0.0901, r_elbow=0.0686, l_wrist=0.1119, r_wrist=0.1011, l_hip=0.0366, r_hip=0.0339, l_knee=0.0772, r_knee=0.0289, l_ankle=0.0239, r_ankle=0.0255
- 相位遮挡 8 窗口 FMS: [0.0279, 0.0247, 0.0261, 0.0285, 0.029, 0.0286, 0.0259, 0.0291]
- 相位遮挡 8 窗口 KIMORE: [0.0506, 0.0323, 0.029, 0.0286, 0.0288, 0.0298, 0.0301, 0.0344]
- 相位 ρ(FMS,KIMORE) = -0.143; 前半/后半 = 0.95 / 1.14; 关节×相位平坦 ρ = 0.277

### E6 深度主干对照（Temporal Transformer，辅助证据）

- 本域跨库一致性：ρ_attr = 0.319 (sd 0.219), J@5 = 0.37; 同一 FMS 模型跨域 ρ = 0.397, J@5 = 0.37
- top5 FMS: ['r_wrist', 'r_ankle', 'l_wrist', 'l_ankle', 'r_knee']; top5 KIMORE: ['r_wrist', 'l_wrist', 'l_elbow', 'r_elbow', 'l_shoulder']; 共有: ['l_wrist', 'r_wrist']
- 相位 ρ(FMS,KIMORE) = -0.143
