"""v3 controlled paired sampling for A0 vs GWCA (synthetic dataset)."""
import hashlib
import io
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.data.dataset import RetinalVesselDataset
from src.data.reproducibility import (
    EpochSeededRandomSampler, seed_data_worker, training_schedule_sha256,
)


def make_dataset(root):
    root = Path(root)
    for p in ('training/images', 'training/1st_manual', 'training/mask'):
        (root / p).mkdir(parents=True)
    y, x = np.indices((66, 70))
    for i in range(21, 41):
        rgb = np.stack(((x * 7 + i) % 255, (y * 5 + i) % 255, (x * 3 + y * 2) % 255), axis=2).astype('uint8')
        gt = (((x + y + i) % 17) < 3).astype('uint8') * 255
        fov = ((x - 35)**2 + (y - 33)**2 < 28**2).astype('uint8') * 255
        Image.fromarray(rgb).save(root / f'training/images/{i}_training.png')
        Image.fromarray(gt).save(root / f'training/1st_manual/{i}_manual1.png')
        Image.fromarray(fov).save(root / f'training/mask/{i}_training_mask.gif')
    return root


def data(root, data_seed, reproducible=True):
    return RetinalVesselDataset(root=root, dataset_name='DRIVE', split='train',
        input_size=(72, 72), crop_size=48, augment=True, patches_per_image=4,
        require_fov=True, seed=3407, data_seed=data_seed,
        deterministic_sampling=reproducible)


def batch_hashes(dataset, seed, epoch, workers):
    dataset.set_epoch(epoch)
    sampler = EpochSeededRandomSampler(dataset, seed)
    sampler.set_epoch(epoch)
    loader = DataLoader(dataset, batch_size=3, sampler=sampler, num_workers=workers,
        worker_init_fn=seed_data_worker,
        generator=torch.Generator().manual_seed(seed + 9176), persistent_workers=False)
    digests=[]
    for batch in loader:
        h=hashlib.sha256()
        for key in ('image','label','fov'):
            h.update(batch[key].numpy().tobytes())
        h.update(','.join(batch['id']).encode())
        digests.append(h.hexdigest())
    return digests


class TestIndexedV3(unittest.TestCase):
    def test_model_global_rng_does_not_affect_paired_data(self):
        with tempfile.TemporaryDirectory() as td:
            root = make_dataset(td)
            a = data(root, data_seed=777)
            # Simulate a different model consuming many global random draws.
            _ = torch.randn(10000)
            random.seed(999999)
            _ = [random.random() for _ in range(5000)]
            b = data(root, data_seed=777)
            self.assertEqual([s['id'] for s in a.samples], [s['id'] for s in b.samples])
            for epoch in (1, 2, 19):
                a.set_epoch(epoch);b.set_epoch(epoch)
                for i in (0, 1, 14, 19, 39, 63):
                    x=a[i];y=b[i]
                    for key in ('image','label','fov'):
                        self.assertTrue(torch.equal(x[key], y[key]), (epoch,i,key))
            self.assertNotEqual(a.indexed_seed(1, 1),a.indexed_seed(1, 2))
            self.assertNotEqual(a.indexed_seed(1, 1),data(root, 42).indexed_seed(1, 1))

    def test_dataloader_matches_across_worker_counts(self):
        with tempfile.TemporaryDirectory() as td:
            root=make_dataset(td)
            a=data(root, 3407);b=data(root, 3407)
            for epoch in (1, 3):
                self.assertEqual(batch_hashes(a,3407,epoch,0), batch_hashes(b,3407,epoch,2))
            self.assertNotEqual(batch_hashes(a,3407,1,0), batch_hashes(b,3407,2,2))

    def test_schedule_fingerprint(self):
        with tempfile.TemporaryDirectory() as td:
            root=make_dataset(td)
            a=data(root,1234);b=data(root,1234);c=data(root,777)
            pa=EpochSeededRandomSampler(a,1234)
            pb=EpochSeededRandomSampler(b,1234)
            pc=EpochSeededRandomSampler(c,777)
            self.assertEqual(training_schedule_sha256(a,pa,15),training_schedule_sha256(b,pb,15))
            self.assertNotEqual(training_schedule_sha256(a,pa,15),training_schedule_sha256(c,pc,15))
            self.assertNotEqual(training_schedule_sha256(a,pa,15),training_schedule_sha256(b,pb,16))

    def test_v2_default_opt_in_only(self):
        with tempfile.TemporaryDirectory() as td:
            root=make_dataset(td)
            old=data(root,42,reproducible=False)
            self.assertFalse(old.deterministic_sampling)
            new=data(root,42,reproducible=True)
            self.assertTrue(new.deterministic_sampling)
            self.assertEqual(len(old),len(new))
            with self.assertRaises(ValueError):new.set_epoch(0)

if __name__=='__main__':unittest.main()
