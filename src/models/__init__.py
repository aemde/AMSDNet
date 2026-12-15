from .amsdnet import (
    AMSDNet,
    AMSDNet_M2_Lite,
    build_amsdnet_m2_lite,
    AMSDNet_E27_vNext,
    AMSDNet_E27,
    AMSDNetV2_E27,
)
from .unet import UNet

try:
    from .fsgnet import FSGNet, FSGNetNoGRM

    HAS_FSGNET = True
except ImportError:
    FSGNet = None
    FSGNetNoGRM = None
    HAS_FSGNET = False


def _raise_fsgnet_unavailable(variant_name: str) -> None:
    raise ImportError(
        f"Requested baseline '{variant_name}', but third-party FSG-Net source files are excluded "
        "from this MIT public release because upstream https://github.com/ZombaSY/FSG-Net-pytorch "
        "lacks an explicit LICENSE file on GitHub (see THIRD_PARTY_NOTICES.md). "
        "AMSD-Net (M2 Lite) and U-Net remain fully executable natively; to fetch the pinned "
        "unmodified upstream FSG-Net code locally under upstream notice, run: "
        "python scripts/setup_upstream_fsgnet.py --accept-upstream-notice"
    )


def build_model(config: dict):
    m_cfg = config.get("model", {})
    model_name = m_cfg.get("name") or config.get("model_name", "AMSDNet")
    model_name = str(model_name).lower()

    if any(k in model_name for k in ["fsgnet_nogrm", "fsgnonogrm"]):
        if FSGNetNoGRM is None:
            _raise_fsgnet_unavailable(model_name)
        return FSGNetNoGRM(
            in_channels=m_cfg.get("in_channels", 3),
            n_classes=m_cfg.get("n_classes", 1),
            base_c=m_cfg.get("base_c", 32),
        )
    elif "fsg" in model_name:
        if FSGNet is None:
            _raise_fsgnet_unavailable(model_name)
        return FSGNet(
            in_channels=m_cfg.get("in_channels", 3),
            n_classes=m_cfg.get("n_classes", 1),
            base_c=m_cfg.get("base_c", 64),
        )
    elif "unet" in model_name:
        return UNet(
            in_channels=m_cfg.get("in_channels", 3),
            n_classes=m_cfg.get("n_classes", 1),
            base_c=m_cfg.get("base_c", 32),
        )
    else:
        default_mhca = False if any(k in model_name for k in ["m2", "lite", "no_mhca"]) else True
        return AMSDNet(
            in_channels=m_cfg.get("in_channels", 3),
            n_classes=m_cfg.get("n_classes", 1),
            base_c=m_cfg.get("base_c", 48),
            depths=tuple(m_cfg.get("depths", [1, 1, 2, 1])),
            kernel_size=m_cfg.get("kernel_size", 7),
            attn_heads=m_cfg.get("attn_heads", 4),
            attn_ds=m_cfg.get("attn_ds", 2),
            grm_alpha=m_cfg.get("grm_alpha", 0.05),
            use_mhca=m_cfg.get("use_mhca", default_mhca),
            use_fsf=m_cfg.get("use_fsf", True),
            use_grm=m_cfg.get("use_grm", True),
            convnext_lite=m_cfg.get("convnext_lite", True),
            deep_supervision=m_cfg.get("deep_supervision", True),
            attention_mode=m_cfg.get("attention_mode"),
            gwca_stages=tuple(m_cfg.get("gwca_stages", [3])),
            gwca_window_size=m_cfg.get("gwca_window_size", 8),
            gwca_gamma_init=m_cfg.get("gwca_gamma_init", 0.01),
        )
