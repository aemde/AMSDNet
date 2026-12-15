import importlib.util
import math
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve().parents[1]/'standard_eval.py'
spec=importlib.util.spec_from_file_location('se',HERE)
se=importlib.util.module_from_spec(spec);spec.loader.exec_module(se)

class TestMetrics(unittest.TestCase):
    def test_confusion_and_mean_iou(self):
        y=np.array([[1,1,0],[0,0,0]],bool)
        p=np.array([[.9,.1,.8],[.3,.2,.9]],float)
        fov=np.array([[1,1,1],[1,1,0]],bool)
        c=se.confusion(y,p,fov)
        self.assertEqual(c,{'tp':1,'tn':2,'fp':1,'fn':1})
        m=se.confusion_metrics(c)
        self.assertAlmostEqual(m['f1'],.5)
        self.assertAlmostEqual(m['vessel_iou'],1/3)
        self.assertAlmostEqual(m['background_iou'],.5)
        self.assertAlmostEqual(m['miou_two_class'],(1/3+.5)/2)

    def test_fov_ignores_outside_predictions(self):
        y=np.array([[1,0],[0,0]],bool)
        fov=np.array([[1,1],[0,0]],bool)
        a=np.array([[.9,.2],[0,0]],float)
        b=np.array([[.9,.2],[1,1]],float)
        self.assertEqual(se.confusion(y,a,fov),se.confusion(y,b,fov))

    def test_macro_and_auc(self):
        y=np.zeros((5,5),bool);y[1:3,1:3]=1
        p=np.ones((5,5),float)*.01;p[y]=.99
        fov=np.ones_like(y)
        d=se.sample_metrics(y,p,fov)
        self.assertAlmostEqual(d['f1'],1)
        self.assertAlmostEqual(d['roc_auc'],1)
        self.assertAlmostEqual(d['average_precision'],1)
        self.assertAlmostEqual(d['miou_two_class'],1)

    def test_strict_checkpoint_rejects_bad_weights(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'ck.pt'
            net=torch.nn.Conv2d(3,2,3)
            torch.save({'state_dict':{'weight':torch.rand(2,3,1,1),'bias':torch.rand(2)}},p)
            with self.assertRaises(ValueError):se.strict_load(net,p)
            torch.save({'state_dict':net.state_dict(),'epoch':13},p)
            meta=se.strict_load(net,p)
            self.assertEqual(meta['checkpoint_epoch'],13)

    def test_out1_explicit(self):
        class Dummy(torch.nn.Module):
            def forward(self,x):
                return (torch.full((1,1,3,3),-2.),torch.full((1,1,3,3),7.),torch.full((1,1,3,3),7.))
        p=se.infer_one(Dummy(),'a0_v4','logits',torch.zeros(1,3,3,3))
        self.assertTrue(np.allclose(p,1/(1+np.exp(2))))

    def test_end_to_end_read_only_synthetic_audit(self):
        import json,sys
        from unittest.mock import patch
        from PIL import Image
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);repo=root/'repo'; (repo/'src/cv').mkdir(parents=True)
            (repo/'src/cv/protocol.py').write_text('# placeholder for mocked fixture\n')
            data=root/'data';data.mkdir();(data/'dataset_manifest.json').write_text('{}')
            items=[]
            for i in (23,24,27,39):
                dr=root/f'case{i}';dr.mkdir()
                arr=np.zeros((64,64,3),dtype=np.uint8);arr[:,:,1]=100
                gt=np.zeros((64,64),dtype=np.uint8);gt[20:40,30:33]=255
                fov=np.full((64,64),255,np.uint8)
                Image.fromarray(arr).save(dr/'image.png')
                Image.fromarray(gt).save(dr/'gt.png')
                Image.fromarray(fov).save(dr/'fov.png')
                items.append(dict(id=str(i),image_path=dr/'image.png',label_path=dr/'gt.png',fov_path=dr/'fov.png'))
            class Dummy(torch.nn.Module):
                def __init__(self):super().__init__();self.bias=torch.nn.Parameter(torch.tensor(0.))
                def forward(self,x):return self.bias.expand(x.size(0),1,x.size(2),x.size(3))
            run=root/'run';run.mkdir();ck=run/'best_inner_f1.pt'
            torch.save({'state_dict':Dummy().state_dict(),'epoch':5},ck)
            (run/'manifest.json').write_text(json.dumps({'state':'complete','fold':1,
                  'seed':3407,'folds':{'outer_test_ids':['23','24','27','39']}}))
            specs=[{'name':'A0_unit','model_class':'a0_v4','cohort':'cv_outer_fold1',
                    'checkpoint':str(ck),'preprocess':'imagenet_centerpad_608'}]
            specfile=root/'spec.json';specfile.write_text(json.dumps(specs))
            argv=['tool','--repo',str(repo),'--data-root',str(data),'--models-json',str(specfile),
                  '--output-root',str(root/'reports'),'--cohort','cv_outer_fold1']
            def mock_read(_sample):
                y=np.zeros((64,64),bool);y[20:40,30:33]=True
                return torch.zeros((1,3,64,64)),y,np.ones((64,64),bool),0
            with patch.object(sys,'argv',argv), patch.object(se,'prepare_samples',return_value=(items,{'fold':1})), \
                 patch.object(se,'model_factory',return_value=(Dummy(),'logits')), \
                 patch.object(se,'read_sample',side_effect=mock_read):
                se.main()
            summaries=list((root/'reports').rglob('summary.csv'))
            self.assertEqual(len(summaries),1)
            self.assertTrue((summaries[0].parent/'A0_unit_per_image.csv').is_file())
            self.assertTrue((summaries[0].parent/'audit_report.json').is_file())

if __name__=='__main__':unittest.main()
