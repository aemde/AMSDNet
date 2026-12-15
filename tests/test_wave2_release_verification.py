"""
Release hygiene, statistical CLI reproducibility, split manifest, and SHA-256 verification.
Uses generic security/hygiene rules publicly and loads optional local `.privacy-audit.json`
when present on a maintainer's machine.
"""
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

_GENERIC_SECRET_PATTERNS = [
    ("GitHub classic PAT", re.compile(r"ghp_[A-Za-z0-9]{20,}")),
    ("GitHub fine-grained PAT", re.compile(r"github_pat_[A-Za-z0-9_]{20,}")),
    ("Private key block", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("Academic ID pattern", re.compile(r"\b[a-z]\d{2}\.\d{4}\.\d{4,6}\b", re.I)),
    ("Local Windows user path", re.compile(r"[a-z]:\\users\\[a-z0-9._-]+\\", re.I)),
    ("Local POSIX home path", re.compile(r"/(?:home|Users)/[a-z0-9._-]+/")),
]


class TestReleaseVerification(unittest.TestCase):
    def test_compute_significance_cli_and_split_membership(self):
        split_obj = json.loads((REPO / "docs/benchmark_evidence/canonical_split_membership.json").read_text(encoding="utf-8"))
        ds = split_obj["datasets"]
        self.assertEqual(len(ds["DRIVE"]["train_image_ids"]), 16)
        self.assertEqual(len(ds["DRIVE"]["inner_val_image_ids"]), 4)
        self.assertEqual(len(ds["DRIVE"]["sealed_official_test_image_ids"]), 20)
        self.assertEqual(len(ds["CHASE_DB1"]["train_subjects"]), 7)
        self.assertEqual(len(ds["CHASE_DB1"]["eval_subjects"]), 7)
        self.assertEqual(ds["CHASE_DB1"]["subject_overlap_count"], 0)
        self.assertEqual(len(ds["CHASE_DB1"]["train_sample_ids"]), 14)
        self.assertEqual(len(ds["CHASE_DB1"]["eval_sample_ids"]), 14)
        self.assertEqual(len(ds["STARE"]["eval_sample_ids"]), 10)
        self.assertEqual(len(ds["HRF"]["eval_sample_ids"]), 21)
        if "train_sample_ids" in ds["STARE"]:
            self.assertEqual(len(ds["STARE"]["train_sample_ids"]), 10)
            self.assertTrue(set(ds["STARE"]["train_sample_ids"]).isdisjoint(ds["STARE"]["eval_sample_ids"]))
        if "train_sample_ids" in ds["HRF"]:
            self.assertEqual(len(ds["HRF"]["train_sample_ids"]), 24)
            self.assertTrue(set(ds["HRF"]["train_sample_ids"]).isdisjoint(ds["HRF"]["eval_sample_ids"]))

        with tempfile.TemporaryDirectory() as td:
            res = subprocess.run(
                [
                    sys.executable,
                    str(REPO / "scripts/compute_significance.py"),
                    "--registry-csv",
                    str(REPO / "docs/benchmark_evidence/canonical_60runs_registry.csv"),
                    "--out-dir",
                    td,
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("STATISTICAL SIGNIFICANCE REPORT", res.stdout)
            per_ds_csv = Path(td) / "significance_per_dataset.csv"
            self.assertTrue(per_ds_csv.is_file())
            self.assertIn("CHASE_DB1", per_ds_csv.read_text(encoding="utf-8"))
            self.assertTrue((Path(td) / "significance_report.csv").is_file())

    def test_sha256_manifest_and_release_privacy_hygiene(self):
        man = json.loads((REPO / "docs/SHA256_AND_GIT_VERIFICATION_MANIFEST.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(man["artifacts"]), 25)
        for rel, info in man["artifacts"].items():
            p = REPO / rel
            self.assertTrue(p.is_file(), f"Missing manifest artifact: {rel}")
            raw = p.read_bytes()
            self.assertEqual(len(raw), info["size_bytes"], f"Size mismatch for {rel}")
            self.assertEqual(hashlib.sha256(raw).hexdigest(), info["sha256"], f"SHA mismatch for {rel}")

        local_cfg = REPO / ".privacy-audit.json"
        local_tokens = []
        if local_cfg.is_file():
            local_tokens = [t.lower() for t in json.loads(local_cfg.read_text(encoding="utf-8")).get("forbidden_tokens", [])]

        forbidden_exts = {".docx", ".pptx", ".pdf"}
        for p in REPO.rglob("*"):
            if ".git" in p.parts or "__pycache__" in p.parts or ".pytest_cache" in p.parts:
                continue
            if not p.is_file() or p.name == ".privacy-audit.json":
                continue
            self.assertNotIn(p.suffix.lower(), forbidden_exts, f"Disallowed document binary in release repo: {p}")
            if p.suffix.lower() in {".py", ".md", ".csv", ".json", ".yml", ".yaml", ".ipynb", ".txt", ".tex", ".cff"}:
                raw = p.read_bytes()
                self.assertNotIn(b"\r\n", raw, f"CRLF found in {p.relative_to(REPO)}")
                txt = raw.decode("utf-8", errors="ignore")
                if p.suffix.lower() == ".ipynb":
                    nb = json.loads(txt)
                    for idx, cell in enumerate(nb.get("cells", [])):
                        self.assertEqual(cell.get("outputs", []), [], f"Non-empty notebook outputs in {p.name} cell {idx}")
                        self.assertIsNone(cell.get("execution_count"), f"Non-null execution_count in {p.name} cell {idx}")
                for label, rx in _GENERIC_SECRET_PATTERNS:
                    self.assertIsNone(rx.search(txt), f"{label} leaked in {p.relative_to(REPO)}")
                low = txt.lower()
                for tok in local_tokens:
                    self.assertNotIn(tok, low, f"Local privacy token {tok!r} leaked in {p.relative_to(REPO)}")


if __name__ == "__main__":
    unittest.main()
