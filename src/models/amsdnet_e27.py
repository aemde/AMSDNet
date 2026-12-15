"""Compatibility layer: redirects amsdnet_e27 to canonical amsdnet."""
from .amsdnet import AMSDNet, AMSDNet_E27_vNext, AMSDNet_E27, AMSDNetV2_E27

__all__ = ["AMSDNet", "AMSDNet_E27_vNext", "AMSDNet_E27", "AMSDNetV2_E27"]
