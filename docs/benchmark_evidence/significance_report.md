# Statistical Significance Report (Single-Source-of-Truth from 60 Verified 100-Epoch Manifests)

- **Model A (Proposed)**: AMSD-Net (Proposed M2)
- **Model B (Baseline)**: FSG-Net (Official Baseline)
- **Academic Pairing Keys**: `['dataset', 'seed', 'split_protocol']` *(per-model `source_run_id` / `run_id` and manifest traceability preserved in CSV)*
- **2-Way Cohort Sample Size**: $N = 15$ paired seed observations (`STARE`: 5, `CHASE_DB1`: 5, `HRF`: 5; `epochs=100`, `completed_updates == planned_updates`)
- **3-Way Cohort Sample Size**: $N = 10$ paired seed observations on `DRIVE` sealed official test set
- **Statistical Tests**: Exact Two-Sided Paired Wilcoxon Signed-Rank Test (`zero_method='wilcox', method='exact'`), Paired Student's $t$-test, & 95% Bootstrap CI (10,000 iterations)

## 1. Per-Dataset Paired Seed Breakdown — 2-Way Protocol (`STARE`, `CHASE_DB1`, `HRF`, $N=5$ Seeds/Cohort)

> **Methodological Note on $N=5$ Paired Seeds**: Under a two-sided Paired Wilcoxon Signed-Rank Test with $N=5$ seeds, the theoretical minimum achievable $p$-value (even when Model A wins all $5/5$ seeds, as on `CHASE_DB1` for both `F1@tau*` and `F1@0.50`) is $2 / 2^5 = 0.0625$. Therefore, both the exact two-sided Wilcoxon $p$-value and the parametric Paired Student's $t$-test $p$-value (along with the per-seed win rate and 95% Bootstrap CI) are reported transparently below.

| Dataset | Protocol | N_Seeds | Metric | Mean AMSD-Net (Proposed M2) | Mean FSG-Net (Official Baseline) | Diff (A - B) | Win Rate (A>B) | 95% Bootstrap CI | Wilcoxon p (2-sided) | Paired t-test p | Cohen's d |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CHASE_DB1 | 2way_train_eval | 5 | F1@tau* | 0.7992 ± 0.0019 | 0.7963 ± 0.0016 | +0.0029 | 5/5 | [+0.0016, +0.0043] | 0.0625 (ns) | 0.0161 (*) | 1.79 |
| CHASE_DB1 | 2way_train_eval | 5 | F1@0.50 | 0.7973 ± 0.0016 | 0.7946 ± 0.0012 | +0.0027 | 5/5 | [+0.0013, +0.0043] | 0.0625 (ns) | 0.0354 (*) | 1.40 |
| CHASE_DB1 | 2way_train_eval | 5 | IoU@tau* | 0.6659 ± 0.0026 | 0.6619 ± 0.0021 | +0.0040 | 5/5 | [+0.0022, +0.0059] | 0.0625 (ns) | 0.0163 (*) | 1.78 |
| CHASE_DB1 | 2way_train_eval | 5 | Specificity | 0.9776 ± 0.0004 | 0.9771 ± 0.0007 | +0.0005 | 4/5 | [-0.0003, +0.0011] | 0.4375 (ns) | 0.2943 (ns) | 0.54 |
| CHASE_DB1 | 2way_train_eval | 5 | Accuracy | 0.9634 ± 0.0003 | 0.9628 ± 0.0004 | +0.0006 | 4/5 | [+0.0001, +0.0009] | 0.1250 (ns) | 0.0561 (ns) | 1.19 |
| CHASE_DB1 | 2way_train_eval | 5 | AUC-ROC | 0.9822 ± 0.0006 | 0.9807 ± 0.0004 | +0.0014 | 5/5 | [+0.0013, +0.0016] | 0.0625 (ns) | 0.0001 (***) | 7.38 |
| HRF | 2way_train_eval | 5 | F1@tau* | 0.8003 ± 0.0026 | 0.7990 ± 0.0008 | +0.0013 | 3/5 | [-0.0008, +0.0036] | 0.6250 (ns) | 0.3428 (ns) | 0.48 |
| HRF | 2way_train_eval | 5 | F1@0.50 | 0.7963 ± 0.0018 | 0.7950 ± 0.0026 | +0.0013 | 3/5 | [-0.0010, +0.0045] | 0.8125 (ns) | 0.4678 (ns) | 0.36 |
| HRF | 2way_train_eval | 5 | IoU@tau* | 0.6700 ± 0.0035 | 0.6683 ± 0.0010 | +0.0017 | 3/5 | [-0.0010, +0.0046] | 0.6250 (ns) | 0.3461 (ns) | 0.48 |
| HRF | 2way_train_eval | 5 | Specificity | 0.9787 ± 0.0005 | 0.9786 ± 0.0003 | +0.0001 | 3/5 | [-0.0001, +0.0004] | 0.4375 (ns) | 0.3909 (ns) | 0.43 |
| HRF | 2way_train_eval | 5 | Accuracy | 0.9637 ± 0.0005 | 0.9634 ± 0.0001 | +0.0003 | 4/5 | [+0.0000, +0.0006] | 0.3125 (ns) | 0.1619 (ns) | 0.77 |
| HRF | 2way_train_eval | 5 | AUC-ROC | 0.9815 ± 0.0011 | 0.9810 ± 0.0005 | +0.0005 | 4/5 | [-0.0006, +0.0014] | 0.6250 (ns) | 0.4330 (ns) | 0.39 |
| STARE | 2way_train_eval | 5 | F1@tau* | 0.8357 ± 0.0023 | 0.8336 ± 0.0034 | +0.0020 | 4/5 | [-0.0009, +0.0056] | 0.3125 (ns) | 0.3342 (ns) | 0.49 |
| STARE | 2way_train_eval | 5 | F1@0.50 | 0.8347 ± 0.0021 | 0.8313 ± 0.0027 | +0.0034 | 5/5 | [+0.0012, +0.0063] | 0.0625 (ns) | 0.0778 (ns) | 1.05 |
| STARE | 2way_train_eval | 5 | IoU@tau* | 0.7196 ± 0.0029 | 0.7179 ± 0.0045 | +0.0017 | 3/5 | [-0.0024, +0.0063] | 0.6250 (ns) | 0.5248 (ns) | 0.31 |
| STARE | 2way_train_eval | 5 | Specificity | 0.9854 ± 0.0002 | 0.9850 ± 0.0001 | +0.0004 | 5/5 | [+0.0002, +0.0006] | 0.0625 (ns) | 0.0323 (*) | 1.44 |
| STARE | 2way_train_eval | 5 | Accuracy | 0.9731 ± 0.0003 | 0.9730 ± 0.0004 | +0.0001 | 3/5 | [-0.0004, +0.0004] | 0.6250 (ns) | 0.7640 (ns) | 0.14 |
| STARE | 2way_train_eval | 5 | AUC-ROC | 0.9866 ± 0.0014 | 0.9876 ± 0.0002 | -0.0010 | 2/5 | [-0.0020, -0.0000] | 0.3125 (ns) | 0.1641 (ns) | -0.76 |

---

## 2. Pooled Exploratory Analysis Across 2-Way Cohorts (`STARE + CHASE_DB1 + HRF`, $N = 15$ Paired Runs)

| Metric | Mean AMSD-Net (Proposed M2) | Mean FSG-Net (Official Baseline) | Diff (A - B) | Win Rate (A>B) | 95% Bootstrap CI | Wilcoxon p | t-test p | Cohen's d |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F1@tau* | 0.8117 ± 0.0176 | 0.8097 ± 0.0177 | +0.0021 | 12/15 | [+0.0007, +0.0035] | 0.0215 (*) | 0.0135 (*) | 0.73 |
| F1@0.50 | 0.8094 ± 0.0186 | 0.8070 ± 0.0179 | +0.0025 | 13/15 | [+0.0011, +0.0040] | 0.0026 (**) | 0.0058 (**) | 0.84 |
| clDice | 0.8309 ± 0.0309 | 0.8306 ± 0.0327 | +0.0003 | 7/15 | [-0.0018, +0.0025] | 0.8469 (ns) | 0.7939 (ns) | 0.07 |
| IoU@tau* | 0.6852 ± 0.0254 | 0.6827 ± 0.0260 | +0.0025 | 11/15 | [+0.0005, +0.0044] | 0.0479 (*) | 0.0274 (*) | 0.64 |
| Sensitivity | 0.8210 ± 0.0113 | 0.8204 ± 0.0130 | +0.0005 | 9/15 | [-0.0020, +0.0031] | 0.5614 (ns) | 0.6925 (ns) | 0.10 |
| Specificity | 0.9806 ± 0.0036 | 0.9802 ± 0.0036 | +0.0003 | 12/15 | [+0.0000, +0.0006] | 0.0215 (*) | 0.0371 (*) | 0.59 |
| Accuracy | 0.9668 ± 0.0047 | 0.9664 ± 0.0049 | +0.0003 | 11/15 | [+0.0001, +0.0005] | 0.0353 (*) | 0.0230 (*) | 0.66 |
| AUC-ROC | 0.9834 ± 0.0026 | 0.9831 ± 0.0033 | +0.0003 | 11/15 | [-0.0004, +0.0010] | 0.4212 (ns) | 0.4064 (ns) | 0.22 |

---

## 3. Separate 3-Way Sealed Official Test Analysis on DRIVE ($N = 10$ Paired Seeds)

> **Protocol Separation Note**: `DRIVE` uses a strict 3-way split (16 train / 4 inner validation to lock $\tau^*$ / 20 sealed official test images) across $N=10$ seeds (`official_test_complete_metrics_all_seeds.csv`), and is therefore analyzed separately from the 2-way datasets (`STARE`, `CHASE_DB1`, `HRF`).

| Dataset | Protocol | N_Seeds | Metric | Mean AMSD-Net (Proposed M2) | Mean FSG-Net (Official Baseline) | Diff (A - B) | Win Rate (A>B) | 95% Bootstrap CI | Wilcoxon p (2-sided) | Paired t-test p | Cohen's d |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DRIVE | 3way_train16_innerval4_sealedtest20 | 10 | F1@tau* | 0.8212 ± 0.0014 | 0.8237 ± 0.0022 | -0.0025 | 2/10 | [-0.0041, -0.0010] | 0.0098 (**) | 0.0171 (*) | -0.92 |
| DRIVE | 3way_train16_innerval4_sealedtest20 | 10 | F1@0.50 | 0.8217 ± 0.0018 | 0.8244 ± 0.0017 | -0.0027 | 1/10 | [-0.0040, -0.0014] | 0.0059 (**) | 0.0046 (**) | -1.18 |
| DRIVE | 3way_train16_innerval4_sealedtest20 | 10 | IoU@tau* | 0.6970 ± 0.0020 | 0.7006 ± 0.0031 | -0.0035 | 2/10 | [-0.0058, -0.0014] | 0.0098 (**) | 0.0161 (*) | -0.93 |
| DRIVE | 3way_train16_innerval4_sealedtest20 | 10 | Specificity | 0.9781 ± 0.0015 | 0.9777 ± 0.0011 | +0.0005 | 7/10 | [-0.0005, +0.0014] | 0.3223 (ns) | 0.3658 (ns) | 0.30 |
| DRIVE | 3way_train16_innerval4_sealedtest20 | 10 | Accuracy | 0.9557 ± 0.0003 | 0.9561 ± 0.0003 | -0.0004 | 1/10 | [-0.0006, -0.0001] | 0.0195 (*) | 0.0177 (*) | -0.92 |
| DRIVE | 3way_train16_innerval4_sealedtest20 | 10 | AUC-ROC | 0.9781 ± 0.0005 | 0.9803 ± 0.0005 | -0.0022 | 0/10 | [-0.0027, -0.0018] | 0.0020 (**) | 0.0000 (***) | -3.18 |


---

## 4. Controlled 10-Seed MHCA Ablation on Sealed DRIVE Test (AMSD-Net (Proposed M2) vs. AMSD-Net + MHCA (M3))

> **Ablation Interpretation Note**: Failure to reject the null hypothesis (e.g., $p > 0.05$ on F1@$\tau^*$) does not establish formal statistical equivalence; it indicates no statistically significant DRIVE F1 difference was detected at $\alpha = 0.05$ alongside the `-87.20%` T4 latency reduction.

| Dataset | Protocol | N_Seeds | Metric | Mean AMSD-Net (Proposed M2) | Mean AMSD-Net + MHCA (M3) | Diff (A - B) | Win Rate (A>B) | 95% Bootstrap CI | Wilcoxon p (2-sided) | Paired t-test p | Cohen's d |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DRIVE | 3way_train16_innerval4_sealedtest20 | 10 | F1@tau* | 0.8212 ± 0.0014 | 0.8173 ± 0.0060 | +0.0039 | 7/10 | [+0.0004, +0.0082] | 0.0840 (ns) | 0.0979 (ns) | 0.58 |
| DRIVE | 3way_train16_innerval4_sealedtest20 | 10 | F1@0.50 | 0.8217 ± 0.0018 | 0.8190 ± 0.0051 | +0.0028 | 6/10 | [-0.0004, +0.0065] | 0.3223 (ns) | 0.1705 (ns) | 0.47 |
| DRIVE | 3way_train16_innerval4_sealedtest20 | 10 | IoU@tau* | 0.6970 ± 0.0020 | 0.6918 ± 0.0084 | +0.0053 | 7/10 | [+0.0004, +0.0113] | 0.0840 (ns) | 0.1072 (ns) | 0.57 |
| DRIVE | 3way_train16_innerval4_sealedtest20 | 10 | Specificity | 0.9781 ± 0.0015 | 0.9786 ± 0.0022 | -0.0004 | 5/10 | [-0.0024, +0.0016] | 0.9219 (ns) | 0.6930 (ns) | -0.13 |
| DRIVE | 3way_train16_innerval4_sealedtest20 | 10 | Accuracy | 0.9557 ± 0.0003 | 0.9551 ± 0.0009 | +0.0006 | 7/10 | [+0.0001, +0.0012] | 0.0488 (*) | 0.0702 (ns) | 0.65 |
| DRIVE | 3way_train16_innerval4_sealedtest20 | 10 | AUC-ROC | 0.9781 ± 0.0005 | 0.9784 ± 0.0017 | -0.0004 | 2/10 | [-0.0013, +0.0008] | 0.3750 (ns) | 0.5300 (ns) | -0.21 |


*Significance levels: `*** p < 0.001`, `** p < 0.01`, `* p < 0.05`, `ns (p >= 0.05)`.*
