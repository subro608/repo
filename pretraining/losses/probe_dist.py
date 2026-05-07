"""Probe-distance contrastive loss (a.k.a. probe_dist / probe_dist_v2).

Same mathematical form as ``dist_contrastive`` but typically operates on
probe-frame 2-D coordinates (horizontal shank position, vertical depth)
rather than 3-D CCF coordinates. Re-exports ``dist_contrastive_loss`` so the
two losses share an implementation while keeping a distinct module name for
config / paper bookkeeping.
"""

from .dist_contrastive import dist_contrastive_loss as probe_dist_loss

__all__ = ["probe_dist_loss"]
