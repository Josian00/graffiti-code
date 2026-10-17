"""Augmentation.

Two principles run through this file.

*Geometry must not resample more than it has to.* The old pipeline called
`RandomRotation([0, 360])` on the finished 224 px crop with the default
nearest-neighbour interpolation and zero fill, which left **11.7% of every
training crop as pure black padding** (17.1% at 45 degrees) on scans of white
paper, and aliased exactly the 2-16 px band the printing process lives in.
Here rotation happens on an oversized 384 px window -- 384 > 224*sqrt(2), so no
padding can ever enter -- with bicubic interpolation, and is then centre-cropped
to 224. The eight flip/90-degree symmetries are applied separately because they
are pixel-exact and free.

*Appearance augmentation should model the scanner, not fantasy.* The old
`ColorJitter(0.3, 0.3, 0.3, 0.3)` rotated hue by up to +/-108 degrees, turning
cyan into magenta. The defaults here span what two scanners actually differ by.
Absolute colour is handled separately and deliberately -- see `color_policy`.

One `ScanParams` is drawn per sample and shared by both views: they are two
crops of one sheet through one scanner, so they must agree on white balance,
focus and noise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F
from torchvision.transforms.v2 import functional as TF
from torchvision.transforms import InterpolationMode

from .config import DataConfig


def apply_dihedral(image: torch.Tensor, index: int) -> torch.Tensor:
    """One of the 8 lossless symmetries of a square (flip x 90-degree rotation)."""
    if index >= 4:
        image = torch.flip(image, dims=[-1])
    return torch.rot90(image, index % 4, dims=(-2, -1))


def rotate_bicubic(image: torch.Tensor, degrees: float) -> torch.Tensor:
    """Rotate a uint8 CHW image bicubically.

    `torchvision.rotate` only offers bicubic for PIL inputs -- on tensors it
    falls back to nearest or bilinear -- so this goes through `grid_sample`,
    which supports bicubic directly and avoids a PIL round trip per crop.

    Nothing outside the source ever reaches the result: the caller rotates a
    384 px window and keeps at most 246 px of the centre, well inside the
    384/sqrt(2) = 271 px square that stays covered at every angle.
    """
    radians = math.radians(degrees)
    cos, sin = math.cos(radians), math.sin(radians)
    matrix = torch.tensor([[[cos, -sin, 0.0], [sin, cos, 0.0]]], dtype=torch.float32)

    batch = image.unsqueeze(0).to(torch.float32)
    grid = F.affine_grid(matrix, list(batch.shape), align_corners=False)
    rotated = F.grid_sample(
        batch, grid, mode="bicubic", padding_mode="reflection", align_corners=False
    )
    return rotated.round_().clamp_(0, 255).to(torch.uint8).squeeze(0)


@dataclass
class ScanParams:
    """Everything sampled once per training example."""

    dihedral: int
    angle: float
    scale: float
    permutation: tuple[int, int, int] | None
    hue_rotation: float | None
    grayscale: bool
    brightness: float
    contrast: float
    saturation: float
    hue: float
    gains: tuple[float, float, float]
    blur_sigma: float | None
    jpeg_quality: int | None
    noise_sigma: float
    chroma_shift: tuple[int, int]

    @classmethod
    def identity(cls) -> "ScanParams":
        """Parameters that change nothing -- what evaluation uses."""
        return cls(
            dihedral=0,
            angle=0.0,
            scale=1.0,
            permutation=None,
            hue_rotation=None,
            grayscale=False,
            brightness=1.0,
            contrast=1.0,
            saturation=1.0,
            hue=0.0,
            gains=(1.0, 1.0, 1.0),
            blur_sigma=None,
            jpeg_quality=None,
            noise_sigma=0.0,
            chroma_shift=(0, 0),
        )


class ScanAugment:
    """Samples and applies augmentation. `train=False` yields a clean pipeline."""

    def __init__(self, cfg: DataConfig, train: bool = True):
        self.cfg = cfg
        self.train = train
        self._mean = torch.tensor(cfg.normalize_mean).view(3, 1, 1)
        self._std = torch.tensor(cfg.normalize_std).view(3, 1, 1)

    # ---------------------------------------------------------------- sampling

    def sample(self, rng: np.random.Generator) -> ScanParams:
        cfg = self.cfg
        if not self.train:
            quiet = ScanParams.identity()
            quiet.grayscale = cfg.color_policy == "gray"  # a gray model must be scored on gray
            return quiet

        uniform = rng.uniform

        def sometimes(probability: float, draw, otherwise=None):
            """`draw()` with this probability, `otherwise` the rest of the time."""
            return draw() if uniform() < probability else otherwise

        def spread(amount: float) -> float:
            """A multiplicative factor within +/- `amount` of 1."""
            return float(uniform(1 - amount, 1 + amount))

        # Channel permutation and a full-range hue rotation leave every edge,
        # dot and halftone cell exactly where it was, while making absolute
        # colour uninformative. That is the point: artwork and process are
        # confounded here, so colour is a shortcut that will not transfer.
        decorrelating = cfg.color_policy == "decorrelate"

        return ScanParams(
            dihedral=int(rng.integers(8)),
            angle=float(uniform(0, 360)) if cfg.rotation == "free" else 0.0,
            scale=sometimes(cfg.scale_jitter_p, lambda: spread(cfg.scale_jitter), 1.0),
            permutation=sometimes(
                cfg.channel_permute_p * decorrelating,
                lambda: tuple(rng.permutation(3).tolist()),
            ),
            hue_rotation=sometimes(
                cfg.hue_rotate_p * decorrelating, lambda: float(uniform(-0.5, 0.5))
            ),
            grayscale=cfg.color_policy == "gray"
            or bool(sometimes(cfg.grayscale_p * decorrelating, lambda: True, False)),
            brightness=spread(cfg.brightness),
            contrast=spread(cfg.contrast),
            saturation=spread(cfg.saturation),
            hue=float(uniform(-cfg.hue, cfg.hue)),
            gains=tuple(uniform(1 - cfg.channel_gain, 1 + cfg.channel_gain, 3).tolist()),
            blur_sigma=sometimes(cfg.blur_p, lambda: float(uniform(*cfg.blur_sigma))),
            jpeg_quality=sometimes(
                cfg.jpeg_p, lambda: int(rng.integers(cfg.jpeg_quality[0], cfg.jpeg_quality[1] + 1))
            ),
            noise_sigma=float(uniform(*cfg.noise_sigma)),
            chroma_shift=sometimes(
                cfg.chroma_shift_p,
                lambda: (int(rng.integers(-1, 2)), int(rng.integers(-1, 2))),
                (0, 0),
            ),
        )

    # ---------------------------------------------------------------- geometry

    def micro_view(self, window: torch.Tensor, params: ScanParams) -> torch.Tensor:
        """Native-resolution detail view, from an oversized uint8 window.

        The window is `cfg.rotate_px` wide so that rotation and scale jitter are
        satisfied by *taking less of it*, never by padding or upsampling.
        """
        out = self.cfg.out_px
        if params.angle:
            window = rotate_bicubic(window, params.angle)
        keep = min(int(round(out * params.scale)), window.shape[-1])
        window = TF.center_crop(window, [keep, keep])
        if keep != out:
            window = TF.resize(window, [out, out], InterpolationMode.BICUBIC, antialias=True)
        return apply_dihedral(window, params.dihedral)

    def macro_view(self, tile: torch.Tensor, params: ScanParams) -> torch.Tensor:
        """Context view: the whole tile, band-limited down to `out_px`.

        Downsampling is the point here -- it buys ~10 mm of context without
        touching the micro view's resolution. Only the lossless symmetries are
        applied, so the macro stream never resamples twice.
        """
        out = self.cfg.out_px
        small = TF.resize(tile, [out + 32, out + 32], InterpolationMode.BILINEAR, antialias=True)
        small = apply_dihedral(small, params.dihedral)
        return TF.center_crop(small, [out, out])

    # -------------------------------------------------------------- appearance

    def appearance(self, image: torch.Tensor, params: ScanParams) -> torch.Tensor:
        """uint8 CHW in, normalised float32 CHW out.

        Ordered the way a scan is actually formed: ink and paper, then the
        optics, then the sensor, then compression.
        """
        if params.permutation is not None:
            image = image[list(params.permutation)]
        if params.hue_rotation is not None:
            image = TF.adjust_hue(image, params.hue_rotation)
        if params.grayscale:
            image = TF.rgb_to_grayscale(image, num_output_channels=3)

        if self.train:
            image = TF.adjust_brightness(image, params.brightness)
            image = TF.adjust_contrast(image, params.contrast)
            image = TF.adjust_saturation(image, params.saturation)
            image = TF.adjust_hue(image, params.hue)
            image = _shift_chroma(image, params.chroma_shift)
            if params.blur_sigma:
                image = TF.gaussian_blur(image, kernel_size=5, sigma=params.blur_sigma)
            if params.jpeg_quality is not None:
                image = TF.jpeg(image, params.jpeg_quality)

        image = image.to(torch.float32).div_(255.0)
        if self.train:
            gains = torch.tensor(params.gains, dtype=torch.float32).view(3, 1, 1)
            image = (image * gains).clamp_(0.0, 1.0)
            if params.noise_sigma:
                image = image.add_(torch.randn_like(image) * params.noise_sigma).clamp_(0.0, 1.0)
        return image.sub_(self._mean).div_(self._std)


def _shift_chroma(image: torch.Tensor, shift: tuple[int, int]) -> torch.Tensor:
    """Displace the red and blue channels by +/-1 px, as real scanners do."""
    red, blue = shift
    if not red and not blue:
        return image
    image = image.clone()
    image[0] = torch.roll(image[0], red, dims=-1)
    image[2] = torch.roll(image[2], blue, dims=-2)
    return image
