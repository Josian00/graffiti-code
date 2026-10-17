"""Synthetic overprints with exact labels.

Half the real training crops used to come from sheets printed by two processes
and carried both labels, even though a 2.37 mm crop from such a sheet usually
contains only one of them -- measurably at least ~22% of them contain no trace
of the second process at all, and by eye closer to half. Training on that
teaches the model to predict "dry toner" from a pure offset crop.

Instead: real overprinted sheets are held out for validation and test (see
`labels.assign_splits`), and training composites its own from single-process
sheets, where the label is exact by construction.

The blend is multiplicative because ink on paper is subtractive -- a second
layer multiplies the transmittance of the first. The donor is divided by its
own paper white first, so its unprinted paper contributes a factor of 1 and
only its ink darkens the base.
"""

from __future__ import annotations

import numpy as np
import torch


def paper_white(image: torch.Tensor, percentile: float = 99.0) -> torch.Tensor:
    """Per-channel white point of a uint8 CHW crop, as float in [1, 255]."""
    sampled = image[:, ::4, ::4].reshape(image.shape[0], -1).to(torch.float32)
    white = torch.quantile(sampled, percentile / 100.0, dim=1)
    return white.clamp_(min=1.0).view(-1, 1, 1)


def ink_fraction(image: torch.Tensor, threshold: float = 0.90) -> float:
    """Fraction of pixels carrying ink, relative to the crop's own paper white."""
    gray = image.to(torch.float32).mean(0)
    return float((gray < gray.max() * threshold).to(torch.float32).mean())


def composite(base: torch.Tensor, donor: torch.Tensor) -> torch.Tensor:
    """Overprint `donor`'s ink onto `base`. Both uint8 CHW of equal size."""
    transmittance = (donor.to(torch.float32) / paper_white(donor)).clamp_(0.0, 1.0)
    blended = base.to(torch.float32) * transmittance
    return blended.round_().clamp_(0, 255).to(torch.uint8)


def masked_region(shape: tuple[int, int], rng: np.random.Generator) -> torch.Tensor | None:
    """Optionally restrict the overprint to a random half of the crop.

    Real overprints rarely cover a crop uniformly -- one process often runs
    across part of it. Returning None means "cover the whole crop", which the
    donor's own ink mask already makes spatially sparse.
    """
    if rng.uniform() < 0.5:
        return None
    height, width = shape
    mask = torch.zeros(1, height, width, dtype=torch.float32)
    if rng.uniform() < 0.5:
        edge = int(rng.integers(height // 4, 3 * height // 4))
        mask[:, :edge, :] = 1.0
    else:
        edge = int(rng.integers(width // 4, 3 * width // 4))
        mask[:, :, :edge] = 1.0
    return mask if rng.uniform() < 0.5 else 1.0 - mask


def overprint(
    base: torch.Tensor, donor: torch.Tensor, rng: np.random.Generator
) -> torch.Tensor:
    """Composite with a random dihedral orientation and an optional region."""
    donor = torch.rot90(donor, int(rng.integers(4)), dims=(-2, -1))
    if rng.uniform() < 0.5:
        donor = torch.flip(donor, dims=[-1])

    blended = composite(base, donor)
    region = masked_region(base.shape[-2:], rng)
    if region is None:
        return blended
    return (blended * region + base * (1.0 - region)).round_().clamp_(0, 255).to(torch.uint8)
