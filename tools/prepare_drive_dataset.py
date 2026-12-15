"""Non-destructive dataset organizer for the two DRIVE ZIP archives used in this project.

Source images/labels : FSG-Net/dataset.zip (dataset/DRIVE/train|val/input|label)
Source real FOV masks: FSG-Net/dataset old.zip (dataset/DRIVE/training|test/mask)

Writes a new, immutable-by-default canonical DRIVE tree. Does NOT change either ZIP.
Never substitutes vessel labels or all-white images for FOV masks.
"""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import re
import shutil
import uuid
import zipfile
from pathlib import Path
from PIL import Image
import numpy as np


def _find_one(names: list[str], prefix: str, stem: str, extensions: tuple[str, ...]) -> str:
    candidates = [n for n in names if n.lower().startswith(prefix.lower())
                  and n.lower().rsplit('/', 1)[-1].rsplit('.', 1)[0] == stem.lower()
                  and Path(n).suffix.lower() in extensions]
    if len(candidates) != 1:
        raise ValueError(f"Expected exactly one {prefix}{stem} (got {len(candidates)}): {candidates}")
    return candidates[0]


def _fov_key(z: zipfile.ZipFile, part: str, number: int):
    suffix = ('training' if part == 'training' else 'test')
    # Correct IMAGE COHORT, not guessed by generic filenames containing 'mask'.
    expected_suffix = f'/drive/{part}/mask/{number:02d}_{suffix}_mask.gif' if part == 'test' else f'/drive/training/mask/{number}_training_mask.gif'
    hits = [n for n in z.namelist() if n.lower().endswith(expected_suffix)]
    if len(hits) != 1:
        raise ValueError(f"FOV not unique/missing for {part} ID={number}: {hits}")
    return hits[0]


def _inspect(raw: bytes, name: str, mode: str) -> tuple[int, int]:
    with Image.open(io.BytesIO(raw)) as im:
        img = np.asarray(im.convert('L')) if mode != 'image' else None
        w, h = im.size
    if w < 64 or h < 64:
        raise ValueError(f"Invalid image size {name}: {(w,h)}")
    if mode == 'fov':
        mask = img > 127
        coverage = float(mask.mean())
        if not (0.20 < coverage < 0.98):
            raise ValueError(f"Suspicious FOV mask coverage {name}: {coverage:.3f}")
    if mode == 'label' and not np.any(img > 127):
        raise ValueError(f"No annotated vessel pixels in {name}")
    return (w,h)


def build(images_zip: Path, fov_zip: Path, output: Path) -> dict:
    if not images_zip.is_file() or not fov_zip.is_file():
        raise FileNotFoundError(f"Required ZIP missing: {images_zip} or {fov_zip}")
    if output.exists():
        raise FileExistsError(f"Destination already exists (will NOT overwrite): {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = output.with_name(output.name + '.stage_' + uuid.uuid4().hex[:8])
    stage.mkdir(parents=True, exist_ok=False)
    manifest = {"sources": {"images_zip": str(images_zip), "fov_zip": str(fov_zip)},
                "protocol": "DRIVE official 20 training / 20 test; no test used for model selection",
                "samples": []}
    try:
        with zipfile.ZipFile(images_zip) as zimg, zipfile.ZipFile(fov_zip) as zfov:
            names = zimg.namelist()
            for group, ids in [('training', range(21, 41)), ('test', range(1, 21))]:
                for num in ids:
                    in_part = 'train' if group == 'training' else 'val'  # FSG zip 'val' is official test
                    key = str(num) if group == 'training' else f'{num:02d}'
                    image_member = _find_one(names, f'dataset/DRIVE/{in_part}/input/', key,
                                             ('.tif','.tiff','.png','.jpg'))
                    label_key = key if group == 'training' else f'{key}_manual1'
                    label_member = _find_one(names, f'dataset/DRIVE/{in_part}/label/', label_key,
                                             ('.png','.gif','.tif','.tiff'))
                    fov_member = _fov_key(zfov, group, num)
                    base = f'{num}_training' if group == 'training' else f'{num:02d}_test'
                    label_stem = str(num) if group == 'training' else f'{num:02d}'
                    files = [
                        (image_member, f'{group}/images/{base}{Path(image_member).suffix.lower()}', 'image', zimg),
                        (label_member, f'{group}/1st_manual/{label_stem}_manual1{Path(label_member).suffix.lower()}', 'label', zimg),
                        (fov_member, f'{group}/mask/{base}_mask.gif', 'fov', zfov),
                    ]
                    dims = {}
                    record = {'group':group, 'id': num, 'files': {}}
                    for member, dest_relative, kind, archive in files:
                        raw = archive.read(member)
                        dims[kind] = _inspect(raw, member, kind)
                        dest = stage / dest_relative
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_bytes(raw)
                        record['files'][kind] = {'path':dest_relative, 'archive_member':member,
                                                  'sha256':hashlib.sha256(raw).hexdigest()}
                    if len(set(dims.values())) != 1:
                        raise ValueError(f"Dimension mismatch ID={num} group={group}: {dims}")
                    record['size_wh'] = list(dims['image'])
                    manifest['samples'].append(record)
            if len(manifest['samples']) != 40:
                raise ValueError('Expected exactly 40 DRIVE images')
        (stage / 'dataset_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        stage.rename(output)  # atomic directory publish on same filesystem
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--images-zip', required=True, type=Path)
    p.add_argument('--fov-zip', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    m = build(a.images_zip, a.fov_zip, a.output)
    print(f"SUCCESS: {len(m['samples'])} images / GT / authentic FOV, 20 train + 20 test")
    print('Canonical DRIVE data root:', a.output)
    print('Use as --data-root; train.py will create 16/4 internal train/val split')


if __name__ == '__main__':
    main()
