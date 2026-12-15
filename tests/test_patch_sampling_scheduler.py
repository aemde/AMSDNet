"""Targeted PPI + optimizer-update schedule + dataset builder regression tests."""
import io
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
import math
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.dataset import RetinalVesselDataset
from src.engine.trainer import UpdateWarmupCosineScheduler, train_one_epoch
from tools.prepare_drive_dataset import build


def _img_bytes(size=(96, 88), mode='RGB', is_fov=False, is_label=False, ext='png'):
    if mode == 'RGB':
        obj = Image.new('RGB', size, (92, 130, 40))
    else:
        arr = np.zeros((size[1], size[0]), dtype=np.uint8)
        if is_fov:
            arr[8:-8,8:-8] = 255
        if is_label:
            arr[20:70,20:30] = 255
        obj = Image.fromarray(arr)
    buf=io.BytesIO()
    obj.save(buf,format={'png':'PNG','gif':'GIF','tif':'TIFF'}[ext])
    return buf.getvalue()

class TestPatchSamplingScheduler(unittest.TestCase):
    def test_train_index_expansion_validation_unchanged(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)/'DRIVE'
            for sub in ('training/images','training/1st_manual','training/mask'):
                (root/sub).mkdir(parents=True)
            for id in range(21,41):
                (root/f'training/images/{id}_training.png').write_bytes(_img_bytes())
                (root/f'training/1st_manual/{id}_manual1.png').write_bytes(_img_bytes(mode='L',is_label=True))
                (root/f'training/mask/{id}_training_mask.gif').write_bytes(_img_bytes(mode='L',is_fov=True,ext='gif'))
            train=RetinalVesselDataset(root=root, split='train', input_size=(96,96), crop_size=48,
                                       patches_per_image=8, val_ratio=.2, require_fov=True)
            val=RetinalVesselDataset(root=root, split='val', input_size=(96,96), patches_per_image=100,
                                     val_ratio=.2,require_fov=True)
            self.assertEqual(len(train.samples), 16)
            self.assertEqual(len(train),128)
            self.assertEqual(len(val),4)
            self.assertEqual(train[0]['image'].shape,(3,48,48))
            self.assertEqual(train[16]['id'],train[0]['id'])
            self.assertTrue(set(s['id'] for s in train.samples).isdisjoint(set(s['id'] for s in val.samples)))
            # Simulate missing FOV: strict experimental mode must fail at construction.
            (root/'training/mask/22_training_mask.gif').unlink()
            with self.assertRaises(FileNotFoundError):
                RetinalVesselDataset(root=root, split='train', input_size=(96,96),require_fov=True)

    def test_scheduler_update_ramp_and_cosine(self):
        p=torch.nn.Parameter(torch.tensor(1.0)); opt=torch.optim.AdamW([p],lr=.001)
        sched=UpdateWarmupCosineScheduler(opt,warmup_updates=16,total_updates=80,min_lr=1e-6)
        sched.set_update(1);self.assertAlmostEqual(opt.param_groups[0]['lr'],.001/16)
        sched.set_update(16);self.assertAlmostEqual(opt.param_groups[0]['lr'],.001)
        sched.set_update(17);self.assertAlmostEqual(opt.param_groups[0]['lr'],.001)
        sched.set_update(80);self.assertAlmostEqual(opt.param_groups[0]['lr'],1e-6)

    def test_optimizer_steps_callbacks(self):
        x=torch.linspace(-1,1,19).unsqueeze(1)
        ds=torch.utils.data.TensorDataset(x,x*2)
        # Trainer expects dict batches; 16 samples, 4 batches, grad accum=4 => 1 update.
        loader=DataLoader([{'image':v,'label':v*2} for v in x], batch_size=4)
        model=torch.nn.Linear(1,1)
        opt=torch.optim.SGD(model.parameters(),lr=.01)
        count=[0]
        sched=UpdateWarmupCosineScheduler(opt,warmup_updates=2,total_updates=8)
        def before(): sched.set_update(count[0]+1)
        def after(ok): count[0]+=int(ok)
        class MSE:
            def __call__(self,out,y): return torch.nn.functional.mse_loss(out,y)
        train_one_epoch(model,loader,opt,MSE(),'cpu',accum_steps=4,
                        normalize_incomplete_accumulation=True,
                        before_optimizer_step=before,after_optimizer_step=after)
        self.assertEqual(count[0],2)  # 19 examples, 5 batches, accumulate 4 => 2 updates

    def test_dataset_organizer_two_archives(self):
        with tempfile.TemporaryDirectory() as td:
            td=Path(td)
            i=td/'data.zip'; f=td/'dataset old.zip'; dest=td/'DRIVE_v1'
            with zipfile.ZipFile(i,'w') as zi,zipfile.ZipFile(f,'w') as zf:
                for num in list(range(21,41))+list(range(1,21)):
                    tr = num>=21
                    key=str(num) if tr else f'{num:02d}'
                    group='train' if tr else 'val'
                    zi.writestr(f'dataset/DRIVE/{group}/input/{key}.tif',_img_bytes(ext='tif'))
                    lk=key if tr else f'{key}_manual1'
                    zi.writestr(f'dataset/DRIVE/{group}/label/{lk}.png',_img_bytes(mode='L',is_label=True))
                    tag='training' if tr else 'test'
                    mask_id=str(num) if tr else f'{num:02d}'
                    zf.writestr(f'dataset/DRIVE/{tag}/mask/{mask_id}_{tag}_mask.gif',
                                _img_bytes(mode='L',is_fov=True,ext='gif'))
            m=build(i,f,dest)
            self.assertEqual(len(m['samples']),40)
            self.assertEqual(len(list((dest/'training/images').iterdir())),20)
            self.assertEqual(len(list((dest/'test/mask').iterdir())),20)
            self.assertTrue((dest/'dataset_manifest.json').is_file())
            with self.assertRaises(FileExistsError):build(i,f,dest)
            train=RetinalVesselDataset(root=dest,split='train',input_size=(96,96),require_fov=True)
            self.assertEqual(len(train.samples),16)
            self.assertEqual(len(RetinalVesselDataset(root=dest,split='test',input_size=(96,96),require_fov=True)),20)

if __name__=='__main__': unittest.main()
