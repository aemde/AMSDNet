# Active Scripts Directory (`scripts/`)

Core reproducible scripts for 4-dataset benchmarking (**DRIVE**, **STARE**, **CHASE_DB1**, **HRF**), controlled component ablation (`M0`–`M4b`), paired statistical testing, GPU/CPU model profiling, and qualitative visualization.

## 1. Shared Utilities (`_common.py`)

- [`_common.py`](_common.py): Minimal-dependency utilities (`stdlib` + `numpy`) centralizing:
  - `CANONICAL_DATASET_PROFILES`, `CANONICAL_VARIANT_CONFIGS`, `VARIANT_DISPLAY_NAMES`, and `get_model_config()`
  - `file_sha256()` (1 MiB streaming SHA-256 helper)
  - `compute_confusion_counts()` & `build_error_map_rgb()` (FOV-masked confusion counts & TP/FP/FN RGB composites)

## 2. Benchmark, Ablation, Profiling & Statistical Scripts

| Script | Purpose | Key Dependencies |
| --- | --- | --- |
| [`run_multidataset_benchmark.py`](run_multidataset_benchmark.py) | Canonical 4-dataset training & evaluation (60 paired runs, crop `384`, effective batch `16`) | PyTorch |
| [`setup_upstream_fsgnet.py`](setup_upstream_fsgnet.py) | Fetches & checksum-verifies pinned upstream FSG-Net locally (excluded from MIT export) | Python stdlib |
| [`run_component_ablation.py`](run_component_ablation.py) | Controlled DRIVE 3-way ablation (`M0`, `M1`, `M1b`, `M4`, `M4b`) & paired comparison vs `M2 Lite` | PyTorch, NumPy |
| [`evaluate_official_test_set.py`](evaluate_official_test_set.py) | Multi-seed test evaluation at calibrated `tau*` and fixed `tau = 0.50` + LaTeX tables | PyTorch |
| [`compute_significance.py`](compute_significance.py) | Paired significance suite (paired *t*-test, exact Wilcoxon, 95% bootstrap CI, Cohen's *dz*) | NumPy, SciPy (optional) |
| [`profile_model.py`](profile_model.py) | Parameter counts, MACs/FLOPs, GPU latency (ms), and peak VRAM profiler | PyTorch, PyYAML |
| [`export_colab_audit_bundle.py`](export_colab_audit_bundle.py) | Packages Colab / local benchmark manifests and hardware profiles into a structured ZIP | NumPy, Pillow, PyTorch (optional) |
| [`export_non_drive_error_maps_colab.py`](export_non_drive_error_maps_colab.py) | Generates per-sample error maps & CSV ledgers for STARE, CHASE_DB1, and HRF | NumPy, Pillow |
| [`generate_unified_visual_report.py`](generate_unified_visual_report.py) | Unified HTML qualitative dashboard & 300 DPI 4-cohort comparison figure generator | NumPy, Pillow |
| [`generate_wave2_figures.py`](generate_wave2_figures.py) | 300 DPI architecture, generalization bar chart, convergence, and protocol figures | NumPy, Matplotlib |
