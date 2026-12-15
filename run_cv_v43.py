"""Leakage-safe DRIVE outer-fold pilot: inner checkpoint selection, outer evaluation ONCE.

This uses the official FSG architecture SOURCE, wrapped to logits. It does not
claim to duplicate the upstream publication's original augmentation/training.
Run one fold first. Never uses DRIVE official test IDs 01..20.
"""
from __future__ import annotations
import argparse
import copy
import csv
import hashlib
import json
import math
import random
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from src.cv.protocol import official_training_samples, make_folds, cv_dataset, fold_sha256
from src.cv.stable_fsg import UpstreamFSGStableLogits, UPSTREAM_SOURCE, UPSTREAM_SHA256
from src.models import build_model
from src.data.reproducibility import EpochSeededRandomSampler, seed_data_worker, training_schedule_sha256
from src.losses import DiceTverskyLoss, DeepSupervisionLoss
from src.engine import evaluate_model, UpdateWarmupCosineScheduler, sync_to_google_drive
from src.engine.numerical_diagnostics import train_one_epoch_checked


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def make_model(which, cfg):
    if which == "A0_no_MHCA":
        return build_model({"model": {"name": "AMSDNet", "in_channels":3, "n_classes":1,
            "base_c":48, "depths":[1,1,2,1], "kernel_size":7, "attn_heads":4,
            "attn_ds":2, "grm_alpha":0.05, "use_mhca":False,
            "deep_supervision":True, "attention_mode":"none"}})
    if which == "FSG_Upstream_Source":
        m = cfg["model"]
        return UpstreamFSGStableLogits(base_c=int(m.get("fsg_base_c",64)),
            depths=tuple(m.get("fsg_depths",[3,3,9,3])), kernel_size=int(m.get("fsg_kernel_size",3)))
    raise ValueError(which)


def safe_sync(path, target):
    if target is not None:
        sync_to_google_drive(path, target)


def run_one(args, cfg, which, fold):
    traincfg=cfg["train"]; dcfg=cfg["dataset"]
    seed_all(args.seed)
    root=Path(args.data_root)
    size=tuple(dcfg.get("input_size",[608,608]))
    samples=official_training_samples(root, seed=int(cfg["experiment"]["split_seed"]), input_size=size)
    data_seed=args.seed
    ppi=int(dcfg.get("patches_per_image",8))
    ds_train=cv_dataset(root, fold["train_ids"], "train",samples,data_seed,ppi,size,dcfg.get("crop_size",288))
    ds_inner=cv_dataset(root, fold["inner_val_ids"],"inner_val",samples,data_seed,ppi,size)
    ds_outer=cv_dataset(root, fold["outer_test_ids"],"outer_test",samples,data_seed,ppi,size)
    assert len(ds_train.samples)==12 and len(ds_inner)==4 and len(ds_outer)==4
    print(f"[CV] Fold {args.fold} | train {fold['train_ids']} | inner {fold['inner_val_ids']} | outer {fold['outer_test_ids']}")
    bs=int(dcfg.get("batch_size",4)); workers=int(dcfg.get("num_workers",2))
    sampler=EpochSeededRandomSampler(ds_train,data_seed)
    train_loader=DataLoader(ds_train,batch_size=bs,sampler=sampler,num_workers=workers,
        pin_memory=torch.cuda.is_available(),persistent_workers=False,
        worker_init_fn=seed_data_worker,generator=torch.Generator().manual_seed(data_seed+9176))
    val_loader=DataLoader(ds_inner,batch_size=1,shuffle=False,num_workers=0)
    outer_loader=DataLoader(ds_outer,batch_size=1,shuffle=False,num_workers=0)

    epochs=(1 if args.smoke else int(args.epochs or traincfg.get("epochs",100))); accum=int(traincfg.get("grad_accum",4))
    updates=math.ceil(len(train_loader)/accum)
    planned=epochs*updates
    fingerprint=training_schedule_sha256(ds_train,sampler,epochs)

    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=make_model(which,cfg).to(device)
    params=sum(p.numel() for p in model.parameters())
    optimizer=torch.optim.AdamW(model.parameters(),lr=float(traincfg.get("lr",1e-3)),
        weight_decay=float(traincfg.get("weight_decay",0.05)))
    scheduler=UpdateWarmupCosineScheduler(optimizer,
        warmup_updates=int(traincfg.get("warmup_epochs",20))*updates,total_updates=planned)
    lcfg=cfg["loss"]
    base=DiceTverskyLoss(bce_weight=lcfg.get("bce_weight",0.5),
        dice_weight=lcfg.get("dice_weight",0.5), tversky_weight=lcfg.get("tversky_weight",1.0),
        alpha=lcfg.get("tversky_alpha",0.35),beta=lcfg.get("tversky_beta",0.65))
    criterion=DeepSupervisionLoss(base,weights=[1.0,0.5,0.25])
    scaler=None
    if device.type=="cuda" and traincfg.get("amp",True):
        scaler=torch.amp.GradScaler("cuda", init_scale=float(traincfg.get("amp_initial_scale", 1024.0)))
    completed=0
    def before_step(): scheduler.set_update(completed+1)
    def after_step(success):
        nonlocal completed
        if success: completed+=1
    run_id=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid.uuid4().hex[:8]
    out=Path(args.output_root)/"DRIVE"/"nested5cv_v43_stable"/f"fold{args.fold}"/which/f"seed{args.seed}"/run_id
    out.mkdir(parents=True,exist_ok=False)
    sync_dest=Path(args.gdrive_sync)/"DRIVE"/"nested5cv_v43_stable"/f"fold{args.fold}"/which/f"seed{args.seed}"/run_id if args.gdrive_sync else None
    commit=subprocess.run(["git","rev-parse","HEAD"],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True)
    dataset_manifest_path = root / "dataset_manifest.json"
    dataset_manifest_sha = hashlib.sha256(dataset_manifest_path.read_bytes()).hexdigest() if dataset_manifest_path.is_file() else "missing"
    manifest={"protocol":"DRIVE official TRAINING-only nested 5fold CV",
      "state":"training", "dataset_manifest_sha256":dataset_manifest_sha, "fold":args.fold,"model":which,"seed":args.seed,
      "git_commit":commit.stdout.strip() if commit.returncode==0 else "unknown",
      "run_id":run_id,"fold_sha256":fold_sha256(fold),"folds":fold,
      "data_schedule_sha256":fingerprint,"upstream_fsg_source_sha256":UPSTREAM_SHA256 if which=="FSG_Upstream_Source" else None,
      "upstream_fsg_source_path":str(UPSTREAM_SOURCE) if which=="FSG_Upstream_Source" else None,
      "upstream_training_equivalence_claimed":False,
      "v43_stability_adapter":"sigmoid->Identity runtime, output raw logits",
      "nonfinite_policy":"fail_fast", "fp32_loss_outside_autocast":True,
      "source_experiment":"v4 Fold1 100 epoch numerically invalid (loss NaN / skipped updates)",
      "architecture_parameter_count":params,"epochs":epochs,"patches_per_image":ppi,
      "inner_val_selection_metric":"f1", "threshold":0.5,
      "outer_evaluation_allowed_only_after_training":True,
      "smoke_mode_no_outer_evaluation":bool(args.smoke),
      "diagnostic_mode_no_outer_evaluation":bool(args.diagnostic),
      "official_DRIVE_test_images_01_to_20_accessed":False,
      "train_patch_count":len(ds_train),"optimizer_updates_per_epoch_planned":updates,
      "optimizer_total_updates_planned":planned}
    def persist_manifest():
        (out/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
        safe_sync(out/"manifest.json",sync_dest)
    persist_manifest()
    (out/"config.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False),encoding="utf-8")
    safe_sync(out/"config.yaml",sync_dest)
    history=[];best=float("-inf");best_epoch=None
    try:
        for epoch in range(1,epochs+1):
            ds_train.set_epoch(epoch);sampler.set_epoch(epoch)
            loss, epoch_updates = train_one_epoch_checked(
                model,train_loader,optimizer,criterion,device,scaler,
                accum_steps=accum,before_optimizer_step=before_step,
                after_optimizer_step=after_step,epoch=epoch)
            if epoch_updates != updates:
                raise RuntimeError(f'Expected {updates} optimizer updates at epoch {epoch}; got {epoch_updates}')
            # Fail closed even if the last optimizer update in an epoch damaged weights.
            named_params=[(name,p) for name,p in model.named_parameters()]
            if not bool(torch.stack([torch.isfinite(p).all() for _,p in named_params]).all().item()):
                raise FloatingPointError(f'Nonfinite FSG weights after epoch {epoch}; abort')
            if epoch%int(traincfg.get("eval_interval",5))==0 or epoch==epochs:
                m=evaluate_model(model,val_loader,device,threshold=0.5)
                rec={"epoch":epoch,"loss":float(loss),"successful_epoch_updates":epoch_updates,"lr":optimizer.param_groups[0]["lr"],
                     "optimizer_updates":completed,**{"inner_"+k:v for k,v in m.items()}}
                history.append(rec)
                import pandas as pd
                pd.DataFrame(history).to_csv(out/"history.csv",index=False)
                safe_sync(out/"history.csv",sync_dest)
                print(f"[{which} fold{args.fold} seed{args.seed} e{epoch:03d}/{epochs}] inner F1={m['f1']:.6f} IoU={m['iou']:.6f} clDice={m['cldice']:.6f}")
                if np.isfinite(m["f1"]) and m["f1"]>best:
                    best=float(m["f1"]);best_epoch=epoch
                    torch.save({"epoch":epoch,"state_dict":model.state_dict(),"metrics":m,
                                "config":cfg,"fold":fold},out/"best_inner_f1.pt")
                    safe_sync(out/"best_inner_f1.pt",sync_dest)
        if best_epoch is None: raise RuntimeError("No finite inner validation checkpoint")
        if completed != planned:
            raise RuntimeError(f"Incomplete optimizer update budget: {completed}/{planned}")
        manifest.update({"state":"checkpoint_selected","selected_epoch_inner_val":best_epoch,
                         "inner_best_f1":best,"successful_optimizer_updates":completed})
        persist_manifest()
        if args.smoke or args.diagnostic:
            state = 'smoke_complete' if args.smoke else 'diagnostic_complete'
            manifest.update({'state':state, 'outer_evaluated_once':False})
            persist_manifest()
            print(f'[{state.upper()}] {which} fold={args.fold} seed={args.seed} updates={completed}/{planned}. Outer fold NOT evaluated.')
            return out, None
        # Outer fold is NEVER used for early stopping, tuning, threshold search.
        # Called exactly once, with the INNER-VAL-selected checkpoint.
        state=torch.load(out/"best_inner_f1.pt",map_location=device,weights_only=False)
        model.load_state_dict(state["state_dict"])
        outer=evaluate_model(model,outer_loader,device,threshold=0.5,save_dir=out/"outer_predictions")
        (out/"outer_metrics.json").write_text(json.dumps(outer,indent=2),encoding="utf-8")
        safe_sync(out/"outer_metrics.json",sync_dest)
        safe_sync(out/"outer_predictions"/"per_sample_metrics.csv",sync_dest)
        manifest.update({"state":"complete","outer_evaluated_once":True,"outer_metrics":outer})
        persist_manifest()
        print(f"[DONE] {which} fold={args.fold} seed={args.seed} selected_epoch={best_epoch} OUTER F1={outer['f1']:.6f}")
        return out,outer
    except Exception as exc:
        manifest.update({"state":"failed","error":str(exc),
                         "successful_optimizer_updates_before_failure":completed,
                         "failed_at_epoch":locals().get('epoch')})
        persist_manifest()
        raise


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",default="configs/drive_cv_v43_fsg_stability.yml")
    p.add_argument("--data-root",required=True)
    p.add_argument("--fold",type=int,default=1,choices=range(1,6))
    p.add_argument("--seed",type=int,default=3407)
    p.add_argument("--epochs",type=int)
    p.add_argument("--smoke",action="store_true",help="One epoch inner-only; outer fold strictly untouched")
    p.add_argument("--diagnostic",action="store_true",help="3-5 epochs inner-only; no outer evaluation")
    p.add_argument("--variants",nargs="+",choices=["A0_no_MHCA","FSG_Upstream_Source"])
    p.add_argument("--gdrive-sync",default=None)
    p.add_argument("--output-root",default="outputs/cv_v43")
    args=p.parse_args()
    cfg=yaml.safe_load(Path(args.config).read_text())
    if args.epochs is not None and not (1<=args.epochs<=300):raise ValueError("epochs must be 1..300")
    if args.smoke and args.diagnostic:
        raise ValueError('--smoke and --diagnostic are mutually exclusive')
    if args.diagnostic and not (3 <= int(args.epochs or 0) <= 5):
        raise ValueError('--diagnostic requires --epochs 3..5')
    all_samples=official_training_samples(args.data_root)
    folds=make_folds(all_samples.keys(),split_seed=int(cfg["experiment"]["split_seed"]),
        inner_count=int(cfg["experiment"].get("inner_val_count",4)))
    fold=folds[args.fold-1]
    variants=args.variants or cfg["model"]["variants"]
    if variants != ['FSG_Upstream_Source']:
        raise ValueError('v4.3 is FSG-only to preserve A0 and prior results; set --variants FSG_Upstream_Source')
    out_results=[]
    for which in variants:
        out,outer=run_one(args,cfg,which,fold)
        out_results.append({"model":which,"fold":args.fold,"seed":args.seed,"outer_f1":(outer["f1"] if outer else None),"folder":str(out)})
    print(json.dumps(out_results,indent=2))

if __name__=="__main__":main()
