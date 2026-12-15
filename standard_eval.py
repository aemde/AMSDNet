#!/usr/bin/env python3
"""Evaluation-only retinal vessel benchmark. Never trains or selects a checkpoint.

Requires user-provided AMSD-Net v4 repository source, canonical DRIVE_v1,
verified checkpoint(s) and an explicit cohort. It will never download weights,
select thresholds, perform adaptation, or relax strict state_dict loading.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
from skimage.morphology import skeletonize

THRESHOLD = 0.5
COHORTS = {"cv_outer_fold1", "official_test"}
MODEL_CLASSES = {"a0_v4", "fsg_upstream_v4", "fsg_upstream_raw", "fsg_adapt_legacy"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sample_id(s):
    return str(int(''.join(c for c in str(s['id']).split('_')[0] if c.isdigit())))


def prepare_samples(repo, data_root: Path, cohort, split_seed, fold):
    from src.cv.protocol import official_training_samples, make_folds
    from src.data.dataset import RetinalVesselDataset
    if cohort == "cv_outer_fold1":
        all_s = official_training_samples(data_root, seed=split_seed)
        folds = make_folds(all_s.keys(), split_seed=split_seed)
        ids = folds[fold - 1]["outer_test_ids"]
        samples = [all_s[i] for i in ids]
        assert all(21 <= int(i) <= 40 for i in ids)
        return samples, {"fold": fold, "split_seed": split_seed, "folds": folds[fold - 1]}
    ds = RetinalVesselDataset(data_root=str(data_root), dataset_name='DRIVE', split='test',
                              input_size=(608, 608), augment=False, require_fov=True)
    samples = sorted(ds.samples, key=lambda s: int(sample_id(s)))
    got = [int(sample_id(s)) for s in samples]
    if got != list(range(1, 21)):
        raise RuntimeError(f"Official test must contain exactly DRIVE IDs 01..20; found {got}")
    return samples, {"split": "official_test", "ids": got}


def read_sample(s):
    from src.data.dataset import center_pad_pil
    paths = [s.get(k) for k in ('image_path','label_path','fov_path')]
    if not all(p is not None and Path(p).is_file() for p in paths):
        raise FileNotFoundError(f"Image/GT/FOV incomplete for {s['id']}: {paths}")
    with Image.open(paths[0]) as obj: im = obj.convert('RGB')
    with Image.open(paths[1]) as obj: gt = obj.convert('L')
    with Image.open(paths[2]) as obj: fov = obj.convert('L')
    if im.size != gt.size or im.size != fov.size:
        raise ValueError(f"Size mismatch {s['id']}: image={im.size}, gt={gt.size}, fov={fov.size}")
    im = center_pad_pil(im, (608,608), fill=0)
    gt = center_pad_pil(gt, (608,608), fill=0, resample=Image.Resampling.NEAREST)
    fov = center_pad_pil(fov, (608,608), fill=0, resample=Image.Resampling.NEAREST)
    x = np.asarray(im, dtype=np.float32) / 255.0
    x = (x - np.array([0.485,0.456,0.406], dtype=np.float32)) / np.array([0.229,0.224,0.225], dtype=np.float32)
    x = torch.from_numpy(np.ascontiguousarray(x.transpose(2,0,1))).unsqueeze(0)
    y = np.asarray(gt) > 127
    m = np.asarray(fov) > 127
    if m.sum() < 1000 or (y & m).sum() < 10:
        raise ValueError(f"Suspicious FOV or ground truth: {s['id']}, fov={m.sum()} vessel={(y&m).sum()}")
    if np.any(y & ~m):
        # Some published masks have boundary disagreements. Count and disclose, not mask silently.
        outside = int((y & ~m).sum())
    else: outside = 0
    return x, y, m, outside


def model_factory(class_name, spec, repo):
    if class_name == 'a0_v4':
        from src.models import build_model
        return build_model({'model':{'name':'AMSDNet','in_channels':3,'n_classes':1,
               'base_c':48,'depths':[1,1,2,1],'kernel_size':7,'attn_heads':4,
               'attn_ds':2,'grm_alpha':0.05,'use_mhca':False,'deep_supervision':True,
               'attention_mode':'none'}}), 'logits'
    if class_name == 'fsg_upstream_v4':
        from src.cv.upstream_fsg import UpstreamFSGLogitAdapter
        return UpstreamFSGLogitAdapter(base_c=int(spec.get('base_c',64)),
               depths=tuple(spec.get('depths',[3,3,9,3])),
               kernel_size=int(spec.get('kernel_size',3))), 'probabilities_from_adapter_backbone'
    if class_name == 'fsg_upstream_raw':
        from src.vendor.FSGNet_OFFICIAL_UNMODIFIED import FSGNet
        return FSGNet(channel=3,n_classes=1,base_c=int(spec.get('base_c',64)),
              depths=tuple(spec.get('depths',[3,3,9,3])),kernel_size=int(spec.get('kernel_size',3))), 'probabilities'
    if class_name == 'fsg_adapt_legacy':
        from src.models.fsgnet import FSGNet
        return FSGNet(in_channels=3,n_classes=1,base_c=int(spec.get('base_c',64)),
              depths=tuple(spec.get('depths',[3,3,9,3])),kernel_size=int(spec.get('kernel_size',3))), 'logits'
    raise ValueError(class_name)


def extract_state_dict(loaded):
    if not isinstance(loaded, dict):
        raise ValueError('Checkpoint must contain state_dict or be a raw state_dict')
    if loaded and all(torch.is_tensor(v) for v in loaded.values()):
        return loaded
    for key in ('state_dict', 'model_state_dict', 'model', 'net', 'model_state'):
        val = loaded.get(key)
        if isinstance(val, dict) and val and all(torch.is_tensor(v) for v in val.values()):
            return val
    raise ValueError(f"No tensor state_dict found; top-level keys={list(loaded)[:15]}")


def clean_keys(sd, model_keys):
    # Strip only common, complete prefix, never match heuristically or use strict=False.
    for prefix in ('module.', '_orig_mod.', 'model.'):
        if sd and all(k.startswith(prefix) for k in sd):
            sd = {k[len(prefix):]: v for k,v in sd.items()}
    if model_keys and all(k.startswith('backbone.') for k in model_keys) and not any(k.startswith('backbone.') for k in sd):
        sd = {'backbone.' + k: v for k,v in sd.items()}
    return sd


def strict_load(model, ckpt: Path):
    try:
        loaded = torch.load(ckpt, map_location='cpu', weights_only=True)
    except Exception as exc:
        raise RuntimeError(f"Safe weights_only load failed for {ckpt.name}; do not disable safety blindly: {exc}") from exc
    sd = clean_keys(extract_state_dict(loaded), set(model.state_dict()))
    model_keys = set(model.state_dict()); got = set(sd)
    missing, extra = sorted(model_keys - got), sorted(got - model_keys)
    mismatched = [(k, tuple(model.state_dict()[k].shape), tuple(sd[k].shape)) for k in model_keys & got
                  if model.state_dict()[k].shape != sd[k].shape]
    if missing or extra or mismatched:
        raise ValueError(f"Checkpoint architecture mismatch. missing={missing[:8]}, extra={extra[:8]}, shape={mismatched[:8]}; no partial load permitted")
    for k, value in sd.items():
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError(f"Non-finite checkpoint tensor: {k}")
    model.load_state_dict(sd, strict=True)
    return {"checkpoint_epoch":loaded.get('epoch') if isinstance(loaded, dict) else None,
            "checkpoint_parameters":sum(p.numel() for p in model.parameters()),"loaded_tensor_count":len(sd)}


def confusion(y, p, fov):
    yy=y[fov].astype(bool); pp=(p[fov]>=THRESHOLD)
    tp=int(np.sum(yy & pp)); tn=int(np.sum(~yy & ~pp)); fp=int(np.sum(~yy & pp)); fn=int(np.sum(yy & ~pp))
    return {'tp':tp,'tn':tn,'fp':fp,'fn':fn}


def confusion_metrics(c):
    tp,tn,fp,fn=(c[k] for k in ('tp','tn','fp','fn'))
    div=lambda a,b: float(a/b) if b else float('nan')
    vessel_iou=div(tp,tp+fp+fn)
    bg_iou=div(tn,tn+fp+fn)
    denom=math.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
    return {'f1':div(2*tp,2*tp+fp+fn),'vessel_iou':vessel_iou,
            'background_iou':bg_iou,'miou_two_class':(vessel_iou+bg_iou)/2,
            'accuracy':div(tp+tn,tp+tn+fp+fn),'sensitivity':div(tp,tp+fn),
            'specificity':div(tn,tn+fp), 'precision':div(tp,tp+fp),
            'mcc':div(tp*tn-fp*fn,denom)}


def calc_cldice(y, p, mask):
    yy = y.astype(bool) & mask
    pp = (p>=THRESHOLD) & mask
    sy=skeletonize(yy); sp=skeletonize(pp)
    if sy.sum()==0 or sp.sum()==0: return float('nan')
    tprec=float(np.sum(sp & yy)/np.sum(sp)); trec=float(np.sum(sy & pp)/np.sum(sy))
    return 2*tprec*trec/(tprec+trec) if tprec+trec else 0.0


def sample_metrics(y,p,mask):
    if p.shape != y.shape or mask.shape != y.shape: raise ValueError('Prediction, label, FOV size mismatch')
    if not np.isfinite(p).all() or np.min(p)<0 or np.max(p)>1:
        raise ValueError('Predictions must be finite probabilities in [0,1]')
    c=confusion(y,p,mask); d={**c,**confusion_metrics(c)}
    d['cldice']=calc_cldice(y,p,mask)
    label=y[mask].astype(np.uint8); prob=p[mask].astype(np.float32)
    d['roc_auc']=float(roc_auc_score(label,prob)) if np.unique(label).size==2 else float('nan')
    d['average_precision']=float(average_precision_score(label,prob)) if np.unique(label).size==2 else float('nan')
    d['fov_pixels']=int(mask.sum())
    return d


def infer_one(model, class_name, mode, x):
    # No AMP: preserve upstream probability output and avoid sigmoid->logit numerical inversion.
    with torch.inference_mode():
        if class_name == 'fsg_upstream_v4':
            outs=model.backbone(x)
        else:
            outs=model(x)
        out=outs[0] if isinstance(outs,(tuple,list)) else outs
        if out.ndim != 4 or out.shape[0] != 1 or out.shape[1] != 1:
            raise ValueError(f"Wrong out_1 shape: {tuple(out.shape)}")
        out=out.float().sigmoid() if mode=='logits' else out.float()
        return out[0,0].detach().cpu().numpy()


def json_safe(value):
    """Make standards-compliant JSON (undefined metrics become null)."""
    if isinstance(value, dict): return {str(k): json_safe(v) for k,v in value.items()}
    if isinstance(value, (list, tuple)): return [json_safe(v) for v in value]
    if isinstance(value, (np.integer,)): return int(value)
    if isinstance(value, (np.floating,)): value=float(value)
    if isinstance(value, float) and not math.isfinite(value): return None
    return value


def save_csv(rows, path):
    if not rows: return
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with open(path, 'w', newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--repo',required=True)
    a.add_argument('--data-root',required=True)
    a.add_argument('--models-json',required=True)
    a.add_argument('--output-root',required=True)
    a.add_argument('--cohort',required=True,choices=sorted(COHORTS))
    a.add_argument('--fold',type=int,default=1,choices=range(1,6))
    a.add_argument('--split-seed',type=int,default=3407)
    a.add_argument('--allow-official-test',action='store_true')
    a.add_argument('--frozen-protocol',action='store_true')
    a.add_argument('--device',choices=['auto','cuda','cpu'],default='auto')
    args=a.parse_args()
    repo=Path(args.repo).resolve(); data=Path(args.data_root).resolve()
    if not (repo/'src/cv/protocol.py').is_file():raise FileNotFoundError('Repo must be AMSD-Net v4 baseline source')
    if not (data/'dataset_manifest.json').is_file():raise FileNotFoundError('Canonical DRIVE_v1 manifest required')
    if args.cohort=='official_test' and not (args.allow_official_test and args.frozen_protocol):
        raise RuntimeError('Official test LOCKED. Need BOTH --allow-official-test and --frozen-protocol after method and threshold frozen.')
    if str(repo) not in sys.path:sys.path.insert(0,str(repo))
    specs=json.loads(Path(args.models_json).read_text(encoding='utf-8'))
    if not isinstance(specs,list) or not specs:raise ValueError('models-json must be nonempty list')
    names=[s.get('name') for s in specs]
    if not all(isinstance(n,str) and n for n in names) or len(set(names))!=len(names):raise ValueError('Model names missing or duplicate')
    # Resolve every checkpoint and provenance BEFORE loading dataset or running inference.
    for spec in specs:
        if spec.get('model_class') not in MODEL_CLASSES:raise ValueError(f"Unsupported model_class: {spec}")
        if spec.get('cohort')!=args.cohort:raise ValueError('Cannot combine models tagged for different evaluation cohorts')
        ck=Path(spec['checkpoint']).expanduser()
        if not ck.is_file():raise FileNotFoundError(f"Checkpoint missing for {spec['name']}: {ck}")
        if spec['model_class']=='fsg_upstream_raw' and args.cohort=='cv_outer_fold1':
            raise ValueError('Full-training official pretrained weights may have seen images 21..40; CV outer fold is not independent.')
        if spec.get('preprocess','imagenet_centerpad_608')!='imagenet_centerpad_608':
            raise ValueError('Only imageNet normalized center-pad 608 inference supported; do not silently change preprocessing')
    samples,cohort_info=prepare_samples(repo,data,args.cohort,args.split_seed,args.fold)
    dataset_hash=sha256(data/'dataset_manifest.json')
    device=torch.device('cuda' if args.device=='auto' and torch.cuda.is_available() or args.device=='cuda' else 'cpu')
    if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA not available')
    run=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8]
    out=Path(args.output_root)/f'{args.cohort}_fold{args.fold if args.cohort.startswith("cv_") else "NA"}'/run
    out.mkdir(parents=True,exist_ok=False)
    try:
        commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],stderr=subprocess.DEVNULL,text=True).strip()
    except Exception: commit='unknown'
    report={'cohort':args.cohort,'cohort_info':cohort_info,'n_images':len(samples),'fixed_threshold':THRESHOLD,
       'metrics':'FOV restricted; per-image macro and aggregate pooled confusion',
       'primary_head':'out_1 only','amp':False,'device':str(device),'repo_commit':commit,
       'dataset_manifest_sha256':dataset_hash,'results':[],
       'comparability_warning':'Same evaluation images/metrics are not enough for fair head-to-head comparison when training cohorts/augmentations/checkpoint-selection differ.'}
    per_model=[]
    for spec in specs:
        name=spec['name']; klass=spec['model_class']; ck=Path(spec['checkpoint'])
        model,mode=model_factory(klass,spec,repo)
        checked=strict_load(model,ck)
        model.to(device).eval()
        source_sha=sha256(repo/'src/vendor/FSGNet_OFFICIAL_UNMODIFIED.py') if klass.startswith('fsg_upstream') else None
        provenance={'checkpoint_sha256':sha256(ck),'source_sha256':source_sha,**checked}
        manifest=ck.parent/'manifest.json'
        if manifest.is_file():
            record=json.loads(manifest.read_text(encoding='utf-8'))
            provenance['checkpoint_manifest']=str(manifest)
            if args.cohort=='cv_outer_fold1':
                if int(record.get('fold',-1))!=args.fold: raise ValueError(f'{name}: fold mismatch with checkpoint manifest')
                mf_ids=record.get('folds',{}).get('outer_test_ids',[])
                if sorted(int(x) for x in mf_ids)!=sorted(int(sample_id(s)) for s in samples):
                    raise ValueError(f'{name}: outer IDs differ from saved training manifest')
            if record.get('dataset_manifest_sha256') not in (None,'missing',dataset_hash):
                raise ValueError(f'{name}: dataset fingerprint mismatched')
        elif args.cohort=='cv_outer_fold1':
            raise FileNotFoundError(f'{name}: CV checkpoint manifest.json missing; reject unverifiable fold')
        rows=[]; counts={'tp':0,'tn':0,'fp':0,'fn':0}
        for sm in samples:
            x,y,m,outside=read_sample(sm)
            prob=infer_one(model,klass,mode,x.to(device))
            row={'sample_id':sample_id(sm),'gt_outside_fov_pixels':outside,**sample_metrics(y,prob,m)}
            for k in counts: counts[k]+=int(row[k])
            rows.append(row)
        assert len(set(r['sample_id'] for r in rows))==len(samples)
        save_csv(rows,out/f'{name}_per_image.csv')
        macro={}
        for key in ('f1','vessel_iou','background_iou','miou_two_class','accuracy','sensitivity','specificity','precision','mcc','cldice','roc_auc','average_precision'):
            valid=[r[key] for r in rows if math.isfinite(r[key])]
            macro[key]=float(np.mean(valid)) if valid else float('nan')
        summary={'name':name,'model_class':klass,'evaluation_cohort':args.cohort,'n_images':len(rows),
                 'macro':macro,'pooled_confusion':counts,'pooled':confusion_metrics(counts),'provenance':provenance,
                 'checkpoint':str(ck),'training_protocol_note':spec.get('training_protocol_note','UNSPECIFIED; interpret cautiously')}
        (out/f'{name}_report.json').write_text(json.dumps(json_safe(summary),indent=2,allow_nan=False), encoding='utf-8')
        report['results'].append(summary)
        per_model.append({'name':name,'cohort':args.cohort,**{'macro_'+k:v for k,v in macro.items()},**{'pooled_'+k:v for k,v in summary['pooled'].items()}})
        print(f"[EVAL] {name}: macro F1={macro['f1']:.6f}, vessel IoU={macro['vessel_iou']:.6f}, mIoU2={macro['miou_two_class']:.6f}",flush=True)
        del model
        if torch.cuda.is_available():torch.cuda.empty_cache()
    save_csv(per_model,out/'summary.csv')
    (out/'audit_report.json').write_text(json.dumps(json_safe(report),indent=2,allow_nan=False),encoding='utf-8')
    print(f'[DONE] Read-only evaluation saved at {out}; no training performed')

if __name__=='__main__':main()
