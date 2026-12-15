# Controlled Component Ablation Study — DRIVE 3-Way Sealed Test ($N = 10$ Seeds)

- **Execution Notebook:** [`notebooks/02_colab_pro_component_ablation.ipynb`](../../../notebooks/02_colab_pro_component_ablation.ipynb) (`50/50` runs completed on NVIDIA L4, PyTorch `2.14.1+cu130`)
- **Reproducibility Runner:** [`scripts/run_component_ablation.py`](../../../scripts/run_component_ablation.py)
- **Total GPU Training Time (`50` runs x `100` epochs):** `1,137.9 minutes` (`18.96 hours` on NVIDIA L4)
- **Partition Protocol:** DRIVE 3-Way Leak-Free (`16 Train / 4 Inner-Val / 20 Sealed Official Test`), `384x384` crop, compound loss `0.5 BCE + 0.5 SoftDice`, validation threshold `tau*` locked per seed across the 10 canonical seeds (`3407, 42, 2026, 1234, 777, 999, 101, 2024, 888, 555`).

## 1. Files in This Bundle

- `ablation_drive_sealed_runs.csv` — Per-seed metrics ledger (`50` rows = `5` ablation variants x `10` seeds).
- `ablation_summary_vs_m2.csv` — Mean ± SD summary across `6` configurations (including canonical `M2_plus_fsf_grm_no_mhca`).
- `ablation_pairwise_comparisons.csv` — `32` paired statistical test rows (`8` component contrasts x `4` metrics, covering paired *t*-test, exact two-sided Wilcoxon, 95% bootstrap CI, and Cohen's $d_z$).
- `ablation_hardware_profile.json` — Parameter count, FP32 `608x608` CUDA Event latency, FPS throughput, and peak VRAM on NVIDIA L4.
- `ablation_drive_10seeds_comparison.png` — 300-DPI comparison figure against canonical `M2 Lite` (`0.8212`) and `M3 +MHCA` (`0.8173`).
- `Component_Ablations_Summary_Bundle.zip` — Original summary bundle exported from the Colab Pro run.

## 2. Performance & Hardware Efficiency Summary (NVIDIA L4, `608x608` FP32)

| Model Variant | Active Components | Params | L4 Latency (FPS) | Peak VRAM | `F1@tau*` (Mean ± SD) | Median (IQR) | `F1@0.50` | `IoU@tau*` | `clDice` | `AUC-ROC` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M0_vanilla_cnn`** | `3x3` + 2-scale skip (no DS) | `8.16M` | **`74.98 ms`** (`13.34`) | `1505.5 MB` | `0.8217 ± 0.0027` | `0.8216 (0.0041)` | `0.8225` | `0.6978` | `0.8188` | **`0.9792`** |
| **`M1_convnext_base`** | `ConvNeXt 7x7` + 2-scale skip | **`7.99M`** | `98.63 ms` (`10.14`) | **`1503.0 MB`** | `0.8197 ± 0.0031` | `0.8216 (0.0039)` | `0.8207` | `0.6949` | `0.8178` | `0.9780` |
| **`M1b_convnext_plus_fsf`** | `ConvNeXt 7x7` + `FSF` + `DS` | `9.83M` | `118.10 ms` (`8.47`) | `1984.1 MB` | `0.8216 ± 0.0016` | `0.8214 (0.0020)` | `0.8222` | `0.6976` | `0.8212` | `0.9786` |
| **`M4_no_deep_supervision`** | `ConvNeXt 7x7` + `FSF` + `GRM` | `10.62M` | `159.73 ms` (`6.26`) | `2089.0 MB` | `0.8199 ± 0.0021` | `0.8202 (0.0021)` | `0.8213` | `0.6952` | `0.8171` | `0.9781` |
| **`M4b_standard_3x3_enc_plus_fsf_grm`** | `3x3` + `FSF` + `GRM` + `DS` | `10.79M` | `135.91 ms` (`7.36`) | `2092.6 MB` | **`0.8226 ± 0.0040`** | **`0.8237 (0.0021)`** | **`0.8229`** | **`0.6991`** | **`0.8213`** | **`0.9792`** |
| **`M2_plus_fsf_grm_no_mhca`** *(Ref)* | `ConvNeXt 7x7` + `FSF` + `GRM` + `DS` | `10.62M` | `160.01 ms` (`6.25`) | `2089.8 MB` | `0.8212 ± **0.0014**` | `0.8219 (0.0019)` | `0.8217` | `0.6970` | `0.8190` | `0.9781` |

*(External reference on the identical DRIVE sealed test split: `FSG-Net` = `0.8237 ± 0.0022`, Median `0.8242`; `M3 +MHCA` = `0.8173 ± 0.0060`.)*

## 3. Mechanistic Synthesis, Multiplicity Correction, & Trade-Offs ($N = 10$ Paired Seeds)

> **Design Scope:** `M2 - M1b` (`GRM-Lite`), `M2 - M4` (`Deep Supervision`), `M2 - M4b` (`ConvNeXt-Lite vs 3x3`), and `M3 - M2` (`MHCA`) isolate conditional single-component factors over remaining active modules, whereas `M1b - M1` introduces `FSF-Lite` and `Deep Supervision` jointly.

1. **Joint `FSF-Lite + DS` activation (`M1b - M1`) shows an exploratory nominal `clDice` gain:**
   - `M1b - M1` (`clDice`): **`+0.0033` (`0.8212` vs `0.8178`, `7/10` seeds, 95% bootstrap CI `[+0.0009, +0.0062]`, $p_t = 0.0485^*$, exact Wilcoxon $p_W = 0.0371^*$, Cohen's $d_z = +0.72$)**; after Benjamini–Hochberg FDR correction across the 8 `clDice` contrasts in this study, **$q_{\text{BH}} = 0.2968$** (non-significant at 5% FDR).
   - `AUC-ROC` increases on `8/10` seeds (`+0.0006`, $p_W = 0.0840$) and sample `F1@tau*` SD narrows from `0.0031` to `0.0016`.
2. **Conditional contribution of Deep Supervision (`M2` vs `M4`):**
   - `M2` leads directionally on **`7/10` seeds** for `F1@tau*` ($\Delta = +0.0013$, $p_t = 0.1415$, $p_W = 0.1602$, $d_z = +0.51$) and `6/10` for `clDice` ($\Delta = +0.0019$), adding only `+290` parameters and `+0.28 ms` on L4.
3. **`M0` & `M4b` vs `M2 Lite` on DRIVE and variance homogeneity testing:**
   - On clean `DRIVE 608x608` (L4), **`M0` (`0.8217`, `74.98 ms`)** and **`M4b` (`0.8226`, `135.91 ms`)** yield descriptively higher mean `F1@tau*` and faster inference than **`M2 Lite` (`0.8212`, `160.01 ms`)**; `ConvNeXt-Lite 7x7` also trades a small `AUC-ROC` difference on DRIVE (`M2 - M0`: `-0.0011`, $p_W = 0.0020$).
   - **SD & Fligner–Killeen check:** `M4b` achieves median `0.8237` but hits 1 early plateau at `seed 42` (`epoch 15`, `F1 = 0.8123`), giving SD `0.0040` vs `0.0014` for `M2 Lite` (0 early stalls). Variance homogeneity tests remain inconclusive (**Fligner–Killeen $p = 0.2132$**; median-centered Levene $p = 0.2600$), so `M2` stability is reported strictly as a sample-level descriptive observation while `M2 Lite` is retained for its unified 4-cohort architecture and Pareto efficiency vs `FSG-Net` & `M3`.
4. **`GRM-Lite` on clean DRIVE retinas (`M2` vs `M1b`):**
   - In clean DRIVE images without severe lesions, `GRM-Lite` slightly reduces `AUC-ROC` (`-0.0005`, `2/10`, $p_W = 0.0488^*$) and adds `+41.91 ms` on L4; any potential role in suppressing exudate false positives (`STARE`) or pediatric glare (`CHASE_DB1`) remains a mechanistic hypothesis supported by end-to-end evidence pending lesion-cohort ablations.
