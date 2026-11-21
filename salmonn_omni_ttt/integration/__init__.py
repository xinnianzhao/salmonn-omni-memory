"""Adapters connecting TTT memory to an unchanged SALMONN-Omni checkout."""

from .model import SalmonnOmniTTTAdapter
from .prefix import MemoryPrefixPacker

__all__ = ["MemoryPrefixPacker", "SalmonnOmniTTTAdapter"]
