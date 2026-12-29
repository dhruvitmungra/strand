"""Strand: a small image-to-image network that paints hair, scalp and skin."""

from .model import IN_CHANNELS, OUT_CHANNELS, StrandNet, count_macs

__all__ = ["IN_CHANNELS", "OUT_CHANNELS", "StrandNet", "count_macs"]
