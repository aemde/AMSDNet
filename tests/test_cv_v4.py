"""Fast CV-v4 isolation and upstream source smoke tests."""
import hashlib
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image

from src.cv.protocol import make_folds, cv_dataset, fold_sha256, official_training_samples
from src.cv.upstream_fsg import UPSTREAM_SOURCE, UPSTREAM_SHA256, HAS_UPSTREAM_VENDOR, UpstreamFSGLogitAdapter
from src.data.reproducibility import EpochSeededRandomSampler, training_schedule_sha256


class CVV4Tests(unittest.TestCase):
    def test_cv_outer_disjoint_and_complete(self):
        folds=make_folds([str(i) for i in range(21,41)])
        self.assertEqual(len(folds),5)
        self.assertEqual(len({x for f in folds for x in f['outer_test_ids']}),20)
        for fold in folds:
            tr=set(fold['train_ids']); val=set(fold['inner_val_ids']); outer=set(fold['outer_test_ids'])
            self.assertEqual((len(tr),len(val),len(outer)),(12,4,4))
            self.assertFalse(tr&val or tr&outer or val&outer)
            self.assertEqual(len(tr|val|outer),20)
        self.assertEqual(make_folds([str(i) for i in range(21,41)]),folds)
        self.assertNotEqual(make_folds([str(i) for i in range(21,41)],split_seed=43),folds)

    def test_official_test_ids_refused(self):
        with self.assertRaises(ValueError):
            make_folds([str(i) for i in range(1,21)])
        with self.assertRaises(ValueError):
            make_folds([str(i) for i in range(21,40)])

    def test_canonical_dataset_split_and_schedule(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            for folder in ('images','1st_manual','mask'):
                (root/'training'/folder).mkdir(parents=True)
            for i in range(21,41):
                im=np.zeros((72,72,3),dtype=np.uint8);im[...,1]=i
                gt=np.zeros((72,72),dtype=np.uint8);gt[20:35,20:24]=255
                fov=np.zeros((72,72),dtype=np.uint8);fov[4:68,4:68]=255
                Image.fromarray(im).save(root/'training/images'/f'{i}_training.png')
                Image.fromarray(gt).save(root/'training/1st_manual'/f'{i}_manual1.png')
                Image.fromarray(fov).save(root/'training/mask'/f'{i}_training_mask.png')
            all_samples=official_training_samples(root,input_size=(80,80))
            folds=make_folds(all_samples.keys())
            fold=folds[0]
            a=cv_dataset(root,fold['train_ids'],'train',all_samples,3407,2,(80,80),32)
            b=cv_dataset(root,fold['train_ids'],'train',all_samples,3407,2,(80,80),32)
            i=cv_dataset(root,fold['inner_val_ids'],'inner_val',all_samples,3407,2,(80,80),32)
            o=cv_dataset(root,fold['outer_test_ids'],'outer_test',all_samples,3407,2,(80,80),32)
            self.assertEqual((len(a),len(i),len(o)),(24,4,4))
            a.set_epoch(3);b.set_epoch(3)
            self.assertTrue((a[5]['image']==b[5]['image']).all())
            sa=EpochSeededRandomSampler(a,3407);sb=EpochSeededRandomSampler(b,3407)
            self.assertEqual(training_schedule_sha256(a,sa,3),training_schedule_sha256(b,sb,3))
            self.assertFalse(set(s['id'] for s in i.samples)&set(s['id'] for s in o.samples))

    @unittest.skipUnless(HAS_UPSTREAM_VENDOR, "Optional third-party upstream FSGNet not fetched (run scripts/setup_upstream_fsgnet.py)")
    def test_official_source_and_forward(self):
        import torch
        self.assertEqual(UPSTREAM_SHA256,hashlib.sha256(UPSTREAM_SOURCE.read_bytes()).hexdigest())
        m=UpstreamFSGLogitAdapter(base_c=4,depths=(1,1,1,1)).eval()
        with torch.no_grad(): o=m(torch.randn(1,3,64,64))
        self.assertEqual(len(o),3)
        self.assertTrue(all(torch.isfinite(y).all() for y in o))
        self.assertEqual(tuple(o[0].shape),(1,1,64,64))

if __name__=='__main__':unittest.main()
