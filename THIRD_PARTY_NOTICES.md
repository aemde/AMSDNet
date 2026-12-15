# Third-Party Notices and Attribution

## 1. AMSD-Net Original Code (`LICENSE` — MIT)
Original AMSD-Net model code (`src/models/amsdnet.py`, `src/models/amsdnet_e27.py`, `src/models/unet.py`, `src/models/modules/`), data/training/evaluation engines (`src/data/`, `src/engine/`, `src/losses/`, `src/metrics/`), cross-validation/wrapper utilities (`src/cv/`), reproduction scripts (`scripts/`, `tools/`), and test suites (`tests/`) are licensed under the MIT License in [`LICENSE`](LICENSE).

## 2. FSG-Net Baseline Code Exclusion & Upstream Status
- **Upstream Repository:** `https://github.com/ZombaSY/FSG-Net-pytorch` (Seo et al., *"Full-scale Representation Guided Network for Retinal Vessel Segmentation"*).
- **Upstream Commit Audited:** `9d18c1a5b4a895bd86c958dbd00b0da035d0f8aa` (`models/backbones/FSGNet.py`, Git blob SHA-1 `09b250ed2d90b23183be046e3d492f34bb047d1c`, LF-normalized SHA-256 `fc8127b1b24d4dd8f2973f8ad3e9365b8278c287db69983df9b644a856757632`).
- **License Audit Findings:** As verified on the audit date (`2026-12-15`):
  1. The GitHub repository `ZombaSY/FSG-Net-pytorch` has **no `LICENSE` file** (`license: null`), so default copyright protections apply to its source code.
  2. The companion Hugging Face page [`https://huggingface.co/Zomba/FSG-Net`](https://huggingface.co/Zomba/FSG-Net) hosts only `.gitattributes` and a `README.md` with YAML frontmatter `license: mit`, which does not constitute an explicit source redistribution license for all GitHub Python files.
- **Public Export Compliance Action:**
  - Third-party FSG-Net source files (`src/vendor/FSGNet_OFFICIAL_UNMODIFIED.py` [18,318,831 params, uses `.double()`] and the adapted FP32 comparator `src/models/fsgnet.py` [16,852,527 params]) are **excluded from this clean public MIT export** and retained privately unless explicit upstream permission is obtained.
  - All historical 25-run FSG-Net benchmark evidence CSVs, per-run manifests, configurations (`configs/`), and paired statistical test tables (`docs/benchmark_evidence/`) are preserved intact for scientific transparency.
  - AMSD-Net (`M2 Lite`) installs, tests, trains, and infers completely independently without third-party FSG-Net source files. Users who accept upstream notice terms for local reproduction may fetch the pinned unmodified upstream `FSGNet.py` via:
    ```bash
    python scripts/setup_upstream_fsgnet.py --accept-upstream-notice
    ```

## 3. Retinal Benchmark Datasets
Public datasets (`DRIVE`, `STARE`, `CHASE_DB1`, `HRF`) are not redistributed in this repository; users must download each cohort directly from its official source and comply with its respective dataset terms and citations.
