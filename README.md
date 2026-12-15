# AMSD-Net: Efficient Multi-Scale Feature Fusion and Gated Residual Refinement for Retinal Vessel Segmentation Across Four Public Cohorts

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aemde/AMSDNet/blob/v2.0.0-ijies/notebooks/01_colab_reproduce_amsdnet.ipynb)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**AMSD-Net (Adaptive Multi-Scale Decoder Network — Canonical Configuration `M2_plus_fsf_grm_no_mhca` / `M2 Lite`)**  
Official PyTorch implementation, reproducible training/evaluation pipelines, and multi-seed benchmark manifests for lightweight pure-convolutional retinal vessel segmentation across **DRIVE**, **STARE**, **CHASE_DB1**, and **HRF**.

---

## 1. Architectural Specifications (`src/models/amsdnet.py`)

```mermaid
graph TD
    Input["Fundus Image (H x W x 3)"] --> Stem["ConvNeXt-Lite Stage 1 (H x W, C=48 -> d1=96 with inj1, depth=1)"]
    Stem --> Enc2["Stage 2 (H/2 x W/2, C=96 -> d2=192 with inj2, depth=1)"]
    Enc2 --> Enc3["Stage 3 (H/4 x W/4, C=192 -> d3=384 with inj3, depth=2)"]
    Enc3 --> Enc4["Stage 4 (H/8 x W/8, b4=384, depth=1, Bottleneck - No Inj)"]

    Enc4 --> FSF3["3-Way FullScaleFusionLite (fsf3(d3,b4,d2), H/4, 384 ch)"]
    FSF3 --> GRM3["ResidualGuidedRefinementLite (grm3, alpha=0.05, H/4, 384 ch)"]
    GRM3 --> Up3["ResidualConv up3 (384 -> 192 ch)"]
    Up3 --> FSF2["3-Way FullScaleFusionLite (fsf2(d2,u3,d1), H/2, 192 ch)"]
    FSF2 --> GRM2["ResidualGuidedRefinementLite (grm2, alpha=0.05, H/2, 192 ch)"]
    GRM2 --> Up2["ResidualConv up2 (192 -> 96 ch)"]
    Up2 --> FSF1["3-Way FullScaleFusionLite (fsf1(d1,u2,low1(x)), H, 96 ch)"]
    FSF1 --> GRM1["ResidualGuidedRefinementLite (grm1, alpha=0.05, H, 96 ch)"]
    GRM1 --> Up1["ResidualConv up1 (96 -> 48 ch)"]

    Up1 --> Head1["head1: Primary Output (H x W, w=1.0)"]
    Up2 --> Head2["head2: Aux Deep Supervision (H/2 -> H, w=0.4)"]
    Up3 --> Head3["head3: Aux Deep Supervision (H/4 -> H, w=0.2)"]
```

1. **Full-Resolution ConvNeXt-Lite Encoder (`2,710,896` parameters):** Operates across four spatial scales $H, H/2, H/4, H/8$ with internal block widths `[48, 96, 192, 384]` and stage depths `[1, 1, 2, 1]` (`kernel_size=7`). Each `ConvNeXtLiteBlock` (`src/models/modules/convnext_block.py`) uses a $7\times 7$ depthwise convolution, `LayerNorm2d`, and a $4\times$ inverted bottleneck via $1\times 1$ pointwise convolutions with `GELU` and direct identity skip connection (without `DropPath` or learnable `LayerScale` $\gamma$). Parallel multiscale input injection (`x, x2, x4` downsampled via bilinear `F.interpolate` and projected via $3\times 3$ `ConvBNAct` in `inj1(3->48)`, `inj2(3->96)`, `inj3(3->192)`) is concatenated at Stages 1, 2, and 3 to yield encoder outputs `[d1, d2, d3, b4] = [96, 192, 384, 384]` (Stage 4 has no injection branch).
2. **3-Way Full-Scale Fusion Lite (`FSF-Lite`, `src/models/modules/full_scale_fusion.py`):** At each decoder stage (`fsf3(d3, b4, d2)` at $H/4$ [`384` ch], `fsf2(d2, u3, d1)` at $H/2$ [`192` ch], `fsf1(d1, u2, low1(x))` at $H$ [`96` ch]), projects three multi-scale feature streams via $1\times 1$ `ConvBNAct` (`cur_proj`, `up_proj`, `low_proj`), aligns spatial resolutions via bilinear interpolation, concatenates (`3 * out_ch`), and fuses them via a single standard $3\times 3$ `ConvBNAct` block (`self.fuse = ConvBNAct(3 * out_ch, out_ch, k=3)`).
3. **Alpha-Scaled Gated Residual Refinement (`GRM-Lite`, $\alpha = 0.05$, `src/models/modules/residual_refinement.py`):** Projects the guidance stream via `guide_proj = ConvBNAct(guide_ch, dim, k=1)`, computes a 1-channel spatial confidence gate $\text{gate} = \sigma(\text{Conv}_{1\times 1}(\text{GELU}(\text{BN}(\text{Conv}_{1\times 1}(\text{cat}[\text{base}, \text{guide}])))))$ and a depthwise-separable residual branch $\delta = \text{BN}(\text{PWConv}_{1\times 1}(\text{GELU}(\text{BN}(\text{DWConv}_{3\times 3}(\text{base} \odot \text{gate})))))$, applying an alpha-scaled update $Y = \text{GELU}(\text{BN}(\text{base} + 0.05 \cdot \delta))$ with `use_mhca=False` (instantiated directly via `AMSDNet.m2_lite()` or `build_amsdnet_m2_lite()`).
4. **Elimination of Multi-Stage `MHCA` (`AMSDNet.m2_lite()` / `build_amsdnet_m2_lite()`, `use_mhca=False`):** Note that `AMSDNet()` defaults to `use_mhca=True` (`M3_full_e27_vnext`, `12,171,702` params), whereas the proposed **AMSD-Net (`M2 Lite`, `10,619,382` params)** must be instantiated via `AMSDNet.m2_lite()` or `build_amsdnet_m2_lite()`. Controlled 10-seed ablation on sealed 3-way DRIVE test shows that removing `MHCA` cuts inference latency by **`-87.20%`** (`1248.0 ms` $\to$ `159.8 ms` on Tesla T4; `27,405.39 ms` $\to$ `799.56 ms` on HRF L4, `-97.08%`) while detecting no statistically significant sealed DRIVE F1 difference (`0.8212 ± 0.0014` vs. `0.8173 ± 0.0060`, `7/10` seeds directionally favoring `M2 Lite`, `t(9) = 1.847, p_t = 0.0979`, exact Wilcoxon `W = 10.0, p_W = 0.0840`; non-significant $p > 0.05$, not a formal equivalence claim). A follow-up controlled 50-run component-focused ablation on sealed DRIVE (`M0`, `M1`, `M1b`, `M4`, `M4b` $\times$ `10` canonical seeds on NVIDIA L4) is archived in [`docs/benchmark_evidence/component_ablation_drive_10seeds/`](docs/benchmark_evidence/component_ablation_drive_10seeds/), showing a nominal unadjusted `clDice` shift from joint `FSF-Lite + DS` (`M1b - M1`, $+0.0033$, $p_W = 0.0371^*$; non-significant after 8-contrast BH-FDR, $q = 0.2968$) and lowest descriptive sample variance in `M2 Lite` (`SD = 0.0014` vs. `0.0040` for faster `3x3 M4b`, Fligner $p = 0.2132$).
5. **Deep Supervision Compound Loss & Training Protocol (`scripts/run_multidataset_benchmark.py`):** Trained for 100 epochs under `0.5 BCEWithLogits + 0.5 Soft Dice` (`w_tversky = 0.0`) with auxiliary logits upsampled to full resolution $H\times W$ using weights `[1.0, 0.4, 0.2]`, `AdamW(lr=1e-3, weight_decay=0.05)`, `UpdateWarmupCosineScheduler` (10-epoch warmup, `min_lr=1e-6`), threshold sweep `tau in [0.10, 0.90]` step `0.02`, and effective batch size `16`.

---

## 2. Canonical 60-Run Benchmark Summary (`docs/benchmark_evidence/canonical_60runs_registry.csv`)

| Dataset (Protocol) | Variant | Params (MiB) | F1 @ $\tau^*$ (Mean ± SD) | F1 @ $0.50$ (Mean ± SD) | IoU @ $\tau^*$ | Specificity @ $\tau^*$ | AUC-ROC | Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **STARE** (`10/10` 2-Way, 5 Seeds) | **AMSD-Net (M2 Lite)** | **10.62M (40.51)** | **`0.8357 ± 0.0023`** | **`0.8347 ± 0.0021`** | **`0.7196 ± 0.0029`** | **`0.9854 ± 0.0002`*** | `0.9866 ± 0.0014` | — |
| **STARE** (`10/10` 2-Way, 5 Seeds) | Baseline FSG-Net | 16.85M (64.29) | `0.8336 ± 0.0034` | `0.8313 ± 0.0027` | `0.7179 ± 0.0045` | `0.9850 ± 0.0001` | `0.9876 ± 0.0002` | — |
| **CHASE\_DB1** (`14/14` 2-Way, 5 Seeds) | **AMSD-Net (M2 Lite)** | **10.62M (40.51)** | **`0.7992 ± 0.0019`*** | **`0.7973 ± 0.0016`*** | **`0.6659 ± 0.0026`*** | **`0.9776 ± 0.0004`** | **`0.9822 ± 0.0006`*** | — |
| **CHASE\_DB1** (`14/14` 2-Way, 5 Seeds) | Baseline FSG-Net | 16.85M (64.29) | `0.7963 ± 0.0016` | `0.7946 ± 0.0012` | `0.6619 ± 0.0021` | `0.9771 ± 0.0007` | `0.9807 ± 0.0004` | — |
| **HRF** (`24/21` 2-Way, 5 Seeds) | **AMSD-Net (M2 Lite)** | **10.62M (40.51)** | **`0.8003 ± 0.0026`** | **`0.7963 ± 0.0018`** | **`0.6700 ± 0.0035`** | **`0.9787 ± 0.0005`** | **`0.9815 ± 0.0011`** | **799.56 ms** (L4) |
| **HRF** (`24/21` 2-Way, 5 Seeds) | Baseline FSG-Net | 16.85M (64.29) | `0.7990 ± 0.0008` | `0.7950 ± 0.0026` | `0.6683 ± 0.0010` | `0.9786 ± 0.0003` | `0.9810 ± 0.0005` | 1234.62 ms (L4) |
| **DRIVE** (`16/4/20` 3-Way Sealed, 10 Seeds) | **AMSD-Net (M2 Lite)** | **10.62M (40.51)** | `0.8212 ± 0.0014` | `0.8217 ± 0.0018` | `0.6970 ± 0.0020` | `0.9781 ± 0.0015` | `0.9781 ± 0.0005` | **159.8 ms** (T4) |
| **DRIVE** (`16/4/20` 3-Way Sealed, 10 Seeds) | Baseline FSG-Net | 16.85M (64.29) | **`0.8237 ± 0.0022`*** | **`0.8244 ± 0.0017`*** | **`0.7006 ± 0.0031`*** | `0.9777 ± 0.0011` | **`0.9803 ± 0.0005`*** | 230.7 ms (T4) |
| **DRIVE** (`16/4/20` 3-Way Sealed, 10 Seeds) | AMSD-Net + MHCA (M3) | 12.17M (46.43) | `0.8173 ± 0.0060` | `0.8190 ± 0.0051` | `0.6918 ± 0.0084` | **`0.9786 ± 0.0022`** | `0.9784 ± 0.0017` | 1248.0 ms (T4) |
| **4-Dataset Descriptive Mean** | **M2 Lite vs. FSG-Net** | **-36.99% Params** | **`0.8141` vs. `0.8132`** | **`0.8125` vs. `0.8113`** | **`0.6881` vs. `0.6872`** | **`0.9800` vs. `0.9796`** | `0.9821` vs. `0.9824` | **-30.7% to -35.2%** |

> `*` Nominally significant unadjusted two-sided $p < 0.05$ conditional on fixed splits (on 2-way `STARE`, `CHASE_DB1`, and `HRF`, both `best_epoch` checkpoint selection and `tau*` occur on `val_loader` identically for both models, so they serve as matched within-benchmark comparisons; additionally, `src/data/dataset.py:274-276` uses `BILINEAR` + `>127` mask thresholding when `require_fov=False`, resizing `CHASE_DB1` and `HRF` identically across models while `STARE` pads only and `DRIVE` uses `NEAREST`). Verified partition rules and serialized sample IDs (complete train/val/test filenames for `DRIVE`, subject-disjoint IDs for `CHASE_DB1`, and complete `eval_sample_ids` plus verified `train_sample_ids` for `STARE` and `HRF`) are recorded in [`docs/benchmark_evidence/canonical_split_membership.json`](docs/benchmark_evidence/canonical_split_membership.json); binary `.pth` checkpoints are omitted from this lightweight source archive.
>
> Nominal details: (`CHASE_DB1` F1@$\tau^*$ paired $t(4)=4.000, p_t=0.0161$, F1@$0.50$ $t(4)=3.124, p_t=0.0354$, IoU@$\tau^*$ $t(4)=3.988, p_t=0.0163$, AUC-ROC $t(4)=16.494, p_t=0.0001$, 5/5 seed wins with exact two-sided Wilcoxon floor $W=0.0, p_W=0.0625$; `STARE` Specificity $t(4)=3.218, p_t=0.0323$, 5/5 seed wins, $W=0.0, p_W=0.0625$; `DRIVE` sealed test favors FSG-Net on F1@$\tau^*$ [$\Delta=-0.0025$, 2/10 M2 wins, $t(9)=-2.919, p_t=0.0171$, $W=3.0, p_W=0.0098$], locked F1@$0.50$ [$\Delta=-0.0027$, 1/10 M2 wins, $t(9)=-3.737, p_t=0.0046$, $W=2.0, p_W=0.0059$], IoU@$\tau^*$ [$\Delta=-0.0035$, $p_t=0.0161, p_W=0.0098$], and AUC-ROC [$\Delta=-0.0022$, 0/10 M2 wins, $t(9)=-10.057, p_t < 0.0001$, $W=0.0, p_W=0.0020$]; `M2 Lite` vs `M3 (+MHCA)` on DRIVE shows $\Delta\text{F1@}\tau^*=+0.0039$ across `7/10` seeds [$t(9)=1.847, p_t=0.0979, W=10.0, p_W=0.0840$, non-significant] and $\Delta\text{Acc@}\tau^*=+0.0006$ across `7/10` seeds [$W=8.0, p_W=0.0488^*$]; pooled 15-run 2-way cohorts show $\Delta\text{F1@}\tau^*=+0.0021$, $t(14)=2.823, p_t=0.0135$, $W=20.0, p_W=0.0215$).

---

## 3. Data Availability, Reproduction Tiers & Installation

### Reproduction Tiers
1. **Tier 1 — Registry & Statistical Reproduction (CPU, seconds):** Re-verify all 60 canonical runs, paired statistical tests, 95% bootstrap CIs, and 50-run DRIVE ablation contrasts directly from [`docs/benchmark_evidence/canonical_60runs_registry.csv`](docs/benchmark_evidence/canonical_60runs_registry.csv) and [`docs/benchmark_evidence/component_ablation_drive_10seeds/`](docs/benchmark_evidence/component_ablation_drive_10seeds/).
2. **Tier 2 — Checkpoint Evaluation & Error Map Rendering (Requires User Checkpoints):** Inference/threshold-locked evaluation scripts (`scripts/evaluate_official_test_set.py`, `standard_eval.py`) take trained `.pth` weights as input. Binary model checkpoints across all 110 runs are omitted from this source archive and are not bundled publicly; their exact metadata inventory (`dataset`, `variant`, `seed`, `best_epoch`, `optimal_tau`) is indexed in [`docs/benchmark_evidence/checkpoint_inventory.json`](docs/benchmark_evidence/checkpoint_inventory.json).
3. **Tier 3 — Full Retraining from Public Datasets (GPU):** Download **DRIVE**, **STARE**, **CHASE_DB1**, and **HRF** from their official sources (split manifests and sample SHA-256 provenance recorded in [`docs/benchmark_evidence/canonical_split_membership.json`](docs/benchmark_evidence/canonical_split_membership.json)) and execute the training runners below.

```bash
# Fresh clone at frozen release tag & environment setup (Python 3.10+ recommended)
git clone --branch v2.0.0-ijies --depth 1 https://github.com/aemde/AMSDNet.git
cd AMSDNet
python -m venv .venv
source .venv/bin/activate  # On Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

> **Third-Party Baseline Compliance Notice:** AMSD-Net (`M2 Lite`, `M3`, `U-Net`) installs, tests, and executes completely independently under the MIT [`LICENSE`](LICENSE). Third-party `FSG-Net` source code is **excluded from this public export** because `https://github.com/ZombaSY/FSG-Net-pytorch` has no explicit `LICENSE` file on GitHub (see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)). All historical 25-run FSG-Net manifests, configs, and comparison statistics are preserved intact. Users who accept upstream notice terms for local comparison may fetch the pinned unmodified upstream `FSGNet.py` (`18,318,831` params) via:
> ```bash
> python scripts/setup_upstream_fsgnet.py --accept-upstream-notice
> ```

```python
from src.models import AMSDNet, build_amsdnet_m2_lite

# Instantiate Proposed AMSD-Net (M2 Lite, 10,619,382 params, use_mhca=False)
# NOTE: bare AMSDNet() defaults to use_mhca=True (M3 ablation, 12.17M params)
model = AMSDNet.m2_lite()  # or build_amsdnet_m2_lite()
```

```bash
# DRIVE 3-way split (16 train / 4 inner-val [34,38,39,40_training] / 20 sealed test, 800 updates over 100 epochs):
python scripts/run_multidataset_benchmark.py --dataset DRIVE --inner-val-count 4 --variants M2_plus_fsf_grm_no_mhca M3_full_e27_vnext

# STARE, CHASE_DB1, and HRF 2-way splits (5 paired seeds each):
python scripts/run_multidataset_benchmark.py --dataset STARE --inner-val-count 0 --variants M2_plus_fsf_grm_no_mhca
python scripts/run_multidataset_benchmark.py --dataset CHASE_DB1 --inner-val-count 0 --variants M2_plus_fsf_grm_no_mhca
python scripts/run_multidataset_benchmark.py --dataset HRF --inner-val-count 0 --variants M2_plus_fsf_grm_no_mhca

# Regenerate all paired statistical significance tables directly from the 60-run registry:
python scripts/compute_significance.py --registry-csv docs/benchmark_evidence/canonical_60runs_registry.csv --out-dir docs/benchmark_evidence

# Optional companion: controlled component-focused ablation sweep (M0/M1/M1b/M4/M4b on sealed DRIVE 3-way split):
python scripts/run_component_ablation.py --dry-run
```

### Canonical Notebooks (`notebooks/`)
- [`notebooks/01_colab_reproduce_amsdnet.ipynb`](notebooks/01_colab_reproduce_amsdnet.ipynb) — interactive Colab reproduction notebook (`AMSD-Net M2 Lite` pinned to `v2.0.0-ijies`, SSOT audit & SHA-256 verification, and `run_multidataset_benchmark.py`).
- [`notebooks/02_colab_pro_component_ablation.ipynb`](notebooks/02_colab_pro_component_ablation.ipynb) — Colab Pro notebook (`50/50` runs on NVIDIA L4, pinned to `v2.0.0-ijies`) for controlled component-focused DRIVE ablation (`M0`, `M1`, `M1b`, `M4`, `M4b` on `DRIVE` 3-way sealed test; outputs archived under [`docs/benchmark_evidence/component_ablation_drive_10seeds/`](docs/benchmark_evidence/component_ablation_drive_10seeds/)).

---

## 4. Automated Verification Suite (`tests/`)

```bash
# Verify model contract, 60-run + 50-run ablation manifests, exact SciPy significance, and SHA-256 parity (CPU/no-GPU safe):
python -m unittest tests/test_wave1_contract.py tests/test_wave2_release_verification.py tests/test_scripts_structure_and_common.py -v

# Run full unit test suite (requires PyTorch; third-party FSG-Net checks skip automatically unless fetched locally):
python -m unittest discover -s tests -t tests -v
```
