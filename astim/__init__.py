"""ASTIM: label-free identity correction for multi-object tracking.

Stages (paper Sec. 3):
    astim.adapt.adapt_sequence      per-video feature adaptation
    astim.swap.swap_sequence        pairwise swap test
    astim.memlink.memlink_sequence  identity-memory relinking (MemLink)
Command line: python -m astim.run --help
"""
from .adapt import adapt_sequence
from .swap import swap_sequence
from .memlink import memlink_sequence

__all__ = ['adapt_sequence', 'swap_sequence', 'memlink_sequence']
