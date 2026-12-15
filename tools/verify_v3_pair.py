"""Audit two indexed_v3 run manifests for matched experimental inputs.

Usage:
  python tools/verify_v3_pair.py /path/to/A0/manifest.json /path/to/A3/manifest.json
"""
import argparse
import json
from pathlib import Path

FIELDS = (
    'dataset', 'seed', 'val_split_seed', 'train_ids', 'val_ids',
    'patches_per_image', 'train_patch_count_per_epoch',
    'train_cohort_size', 'planned_updates_per_epoch', 'planned_total_updates',
    'warmup_updates', 'data_seed', 'data_rng_mode', 'data_schedule_sha256',
    'effective_batch_nominal', 'validation_threshold',
)


def verify(path_a, path_b):
    a = json.loads(Path(path_a).read_text(encoding='utf-8'))
    b = json.loads(Path(path_b).read_text(encoding='utf-8'))
    if a.get('data_rng_mode') != 'indexed_v3' or b.get('data_rng_mode') != 'indexed_v3':
        raise ValueError('Both manifests must have data_rng_mode=indexed_v3')
    diff = {f: (a.get(f), b.get(f)) for f in FIELDS if a.get(f) != b.get(f)}
    if diff:
        raise ValueError('Unmatched pair fields: ' + ', '.join(sorted(diff)))
    if a.get('model_mode') == b.get('model_mode'):
        raise ValueError('Expected distinct A0/A3 model modes; got same mode')
    if a.get('test_evaluation_requested') or b.get('test_evaluation_requested'):
        raise ValueError('Official test must remain disabled during model selection')
    return {'seed': a['seed'], 'data_schedule_sha256':a['data_schedule_sha256'],
            'modes': [a['model_mode'], b['model_mode']], 'status': 'PAIRED_INPUTS_MATCH'}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('a0_manifest')
    ap.add_argument('a3_manifest')
    args = ap.parse_args()
    print(json.dumps(verify(args.a0_manifest, args.a3_manifest), indent=2))

if __name__ == '__main__':
    main()
