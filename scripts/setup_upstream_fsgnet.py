#!/usr/bin/env python3
"""Optional user-initiated fetcher for the pinned upstream FSG-Net baseline file.

Third-party source code from `https://github.com/ZombaSY/FSG-Net-pytorch` is NOT
redistributed in this repository because the GitHub repository does not include an
explicit LICENSE file (although the companion Hugging Face card `Zomba/FSG-Net`
specifies `license: mit`).

Run this helper only if you have reviewed `THIRD_PARTY_NOTICES.md` and accept the
upstream copyright/license terms for your local research environment.
"""
from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

PINNED_COMMIT = "9d18c1a5b4a895bd86c958dbd00b0da035d0f8aa"
UPSTREAM_PATH = "models/backbones/FSGNet.py"
UPSTREAM_URL = (
    f"https://raw.githubusercontent.com/ZombaSY/FSG-Net-pytorch/{PINNED_COMMIT}/{UPSTREAM_PATH}"
)
EXPECTED_GIT_BLOB_SHA1 = "09b250ed2d90b23183be046e3d492f34bb047d1c"
EXPECTED_NORMALIZED_SHA256 = "fc8127b1b24d4dd8f2973f8ad3e9365b8278c287db69983df9b644a856757632"

REPO_ROOT = Path(__file__).resolve().parents[1]
DEST_PATH = REPO_ROOT / "src" / "vendor" / "FSGNet_OFFICIAL_UNMODIFIED.py"


def verify_upstream_bytes(raw: bytes) -> tuple[str, str]:
    """Verifies Git blob SHA-1 and LF-normalized SHA-256 against pinned upstream FSG-Net."""
    git_blob_sha1 = hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()
    norm_sha256 = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
    if git_blob_sha1 != EXPECTED_GIT_BLOB_SHA1 or norm_sha256 != EXPECTED_NORMALIZED_SHA256:
        raise RuntimeError(
            "Upstream FSG-Net verification failed: "
            f"blob_sha1={git_blob_sha1} (expected {EXPECTED_GIT_BLOB_SHA1}), "
            f"norm_sha256={norm_sha256} (expected {EXPECTED_NORMALIZED_SHA256})"
        )
    return git_blob_sha1, norm_sha256


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--accept-upstream-notice",
        action="store_true",
        help="Confirm you accept upstream copyright/licensing terms in THIRD_PARTY_NOTICES.md.",
    )
    ap.add_argument(
        "--check-only",
        action="store_true",
        help="Verify checksum of an existing local vendor file without network access.",
    )
    args = ap.parse_args()

    if args.check_only:
        if not DEST_PATH.is_file():
            raise SystemExit(f"Not present: {DEST_PATH} (run with --accept-upstream-notice to fetch)")
        blob_sha1, norm_sha256 = verify_upstream_bytes(DEST_PATH.read_bytes())
        print(f"OK: {DEST_PATH} verified (blob_sha1={blob_sha1}, norm_sha256={norm_sha256})")
        return

    if not args.accept_upstream_notice:
        raise SystemExit(
            "Refusing download without --accept-upstream-notice. Review THIRD_PARTY_NOTICES.md "
            "regarding upstream repository license status before fetching FSG-Net."
        )

    print(f"Fetching pinned upstream FSG-Net ({PINNED_COMMIT}) from:\n  {UPSTREAM_URL}")
    req = urllib.request.Request(UPSTREAM_URL, headers={"User-Agent": "AMSDNet-Upstream-Setup"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = resp.read()

    blob_sha1, norm_sha256 = verify_upstream_bytes(raw)
    DEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    DEST_PATH.write_bytes(raw.replace(b"\r\n", b"\n"))
    print(
        f"Saved verified upstream file to {DEST_PATH.relative_to(REPO_ROOT)}\n"
        f"  git_blob_sha1 : {blob_sha1}\n"
        f"  norm_sha256   : {norm_sha256}\n"
        "NOTE: Unmodified upstream FSGNet has 18,318,831 parameters (vs 16,852,527 in the "
        "private benchmarked FP32 variant); instantiate via src.cv.stable_fsg.UpstreamFSGStableLogits."
    )


if __name__ == "__main__":
    main()
