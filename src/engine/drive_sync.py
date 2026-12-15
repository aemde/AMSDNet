import os
import shutil
import hashlib
from pathlib import Path
from typing import Union


def _sha256(filepath: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    """Computes SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sync_to_google_drive(
    local_path: Union[str, Path],
    drive_dest_dir: Union[str, Path],
    verify_checksums: bool = True,
) -> bool:
    """Automatically backs up model checkpoints, manifests, and full directories to Google Drive with SHA-256 verification.

    Guarantees:
    - Handles both individual files (shutil.copy2) and complete directory trees (shutil.copytree).
    - When verify_checksums=True, verifies existence and byte-level SHA-256 integrity for every copied file.
    - Raises an exception on failure rather than silently swallowing errors.
    """
    local_p = Path(local_path)
    if not local_p.exists():
        raise FileNotFoundError(f"[Drive Sync Error] Source path does not exist: {local_p}")

    dest_dir = Path(drive_dest_dir)
    try:
        dest_dir.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        raise OSError(f"[Drive Sync Error] Could not create destination directory {dest_dir}: {e}")

    target = dest_dir / local_p.name
    if local_p.is_dir():
        shutil.copytree(local_p, target, dirs_exist_ok=True)
        if verify_checksums:
            local_files = [f for f in local_p.rglob("*") if f.is_file()]
            for lf in local_files:
                rel = lf.relative_to(local_p)
                df = target / rel
                if not df.is_file():
                    raise FileNotFoundError(f"[Drive Sync Error] Verification failed: missing file at {df}")
                src_hash = _sha256(lf)
                dst_hash = _sha256(df)
                if src_hash != dst_hash:
                    raise IOError(f"[Drive Sync Error] Checksum mismatch on {df}: src={src_hash} != dst={dst_hash}")
        print(f"[Drive Sync] Successfully synced & verified directory {local_p.name} -> {target}")
    else:
        shutil.copy2(local_p, target)
        if verify_checksums:
            src_hash = _sha256(local_p)
            dst_hash = _sha256(target)
            if src_hash != dst_hash:
                raise IOError(f"[Drive Sync Error] Checksum mismatch on {target}: src={src_hash} != dst={dst_hash}")
        print(f"[Drive Sync] Successfully synced & verified file {local_p.name} -> {target}")

    return True
