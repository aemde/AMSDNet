"""CPU-only synthetic architecture smoke test; never touches DRIVE/STARE data."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import yaml
import torch
from src.models import build_model
from src.models.modules.gated_window_cross_attention import GatedWindowCrossAttention2D


def main():
    parser=argparse.ArgumentParser(description="GWCA architecture smoke test (synthetic, no training dataset)")
    parser.add_argument('--config',default='configs/drive_gwca_s3.yml')
    parser.add_argument('--spatial-size',type=int,default=64)
    a=parser.parse_args()
    torch.set_num_threads(min(2, torch.get_num_threads()))
    cfg=yaml.safe_load(Path(a.config).read_text())
    model=build_model(cfg)
    m=cfg['model']
    mode=m.get('attention_mode','legacy')
    params=sum(p.numel() for p in model.parameters())
    gwca=[(n,x) for n,x in model.named_modules() if isinstance(x,GatedWindowCrossAttention2D)]
    print('Mode:',mode, '| Parameters:',f'{params:,}', '| GWCA modules:',len(gwca))
    if mode=='gwca' and len(gwca)!=len(m['gwca_stages']):
        raise AssertionError('GWCA stage count mismatch')
    hits=[]
    hooks=[obj.register_forward_hook(lambda obj,args,out,n=name: hits.append(n)) for name,obj in gwca]
    model.train()
    x=torch.randn(1,int(m.get('in_channels',3)),a.spatial_size,a.spatial_size)
    outs=model(x)
    assert isinstance(outs,tuple) and len(outs)==3
    for o in outs:
        assert o.shape==(1,int(m.get('n_classes',1)),a.spatial_size,a.spatial_size)
    loss=sum(o.square().mean() for o in outs)
    loss.backward()
    for h in hooks:h.remove()
    if mode=='gwca':
        assert len(hits)==len(gwca),f'GWCA forward not executed: {hits}'
        for name,obj in gwca:
            assert torch.isfinite(obj.gamma.grad).all()
            assert obj.q_proj.weight.grad is not None and obj.q_proj.weight.grad.abs().sum()>0
            assert obj.k_proj.weight.grad is not None and obj.k_proj.weight.grad.abs().sum()>0
            assert obj.v_proj.weight.grad is not None and obj.v_proj.weight.grad.abs().sum()>0
    model.eval()
    with torch.no_grad():
        out=model(x)
    assert out.shape==(1,int(m.get('n_classes',1)),a.spatial_size,a.spatial_size)
    print('PASS: 3-head train output, one-head inference, forward hits:',hits,', backward gradients finite')

if __name__=='__main__':main()
