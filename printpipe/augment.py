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


def rotate_crop(image: torch.Tensor, degrees: float, keep: float, out: int) -> torch.Tensor:
    """Rotate a uint8 CHW image and take `keep` px of its centre, as `out` px.

    Rotation, centre crop and scale jitter are one `grid_sample`: sampling an
    `out`-sized grid whose coordinates are scaled by `keep / source` reads only
    the part that survives, instead of resampling the whole window and throwing
    most of it away.

    `grid_sample` is used rather than `torchvision.rotate` because the latter
    offers bicubic only for PIL inputs -- on tensors it silently falls back to
    bilinear.

    Nothing outside the source reaches the result: the caller passes a 384 px
    window and keeps at most 246 px, well inside the 384/sqrt(2) = 271 px
    square that stays covered at every angle.
    """
    radians = math.radians(degrees)
    cos, sin = math.cos(radians), math.sin(radians)
    extent = keep / image.shape[-1]
    matrix = torch.tensor(
        [[[cos * extent, -sin * extent, 0.0], [sin * extent, cos * extent, 0.0]]],
        dtype=torch.float32,
    )

    batch = image.unsqueeze(0).to(torch.float32)
    grid = F.affine_grid(matrix, [1, batch.shape[1], out, out], align_corners=False)
    sampled = F.grid_sample(
        batch, grid, mode="bicubic", padding_mode="reflection", align_corners=False
    )
    return sampled.round_().clamp_(0, 255).to(torch.uint8).squeeze(0)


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
    exposure: float  # linear-light gain, 1.0 = unchanged
    illumination: torch.Tensor | None  # (3, 2, 2) corner gains, upsampled over the crop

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
            exposure=1.0,
            illumination=None,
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
            exposure=sometimes(
                cfg.exposure_p, lambda: float(2.0 ** uniform(*cfg.exposure_stops)), 1.0
            ),
            illumination=sometimes(
                cfg.illumination_p,
                lambda: _illumination_corners(
                    rng, cfg.illumination_tilt, cfg.illumination_color_tilt
                ),
            ),
        )

    # ---------------------------------------------------------------- geometry

    def micro_view(self, window: torch.Tensor, params: ScanParams) -> torch.Tensor:
        """Native-resolution detail view, from an oversized uint8 window.

        The window is `cfg.rotate_px` wide so that rotation and scale jitter are
        satisfied by *taking less of it*, never by padding or upsampling.

        With no rotation and no scale jitter this is a plain centre crop, which
        resamples nothing at all -- the point of `rotation="dihedral"`.
        """
        out = self.cfg.out_px
        if params.angle == 0.0 and params.scale == 1.0:
            view = TF.center_crop(window, [out, out])
        else:
            view = rotate_crop(window, params.angle, out * params.scale, out)
        return apply_dihedral(view, params.dihedral)

    def macro_source(self, tile: torch.Tensor) -> torch.Tensor:
        """Band-limit a whole tile down to macro resolution.

        Separate from `macro_view` so that a synthetic overprint can be
        composited here, at 256 px, rather than on the 1024 px tile: the result
        is the same to within the resampling, and it is ~18x less arithmetic.
        """
        size = self.cfg.out_px + 32
        return TF.resize(tile, [size, size], InterpolationMode.BILINEAR, antialias=True)

    def macro_view(self, small: torch.Tensor, params: ScanParams) -> torch.Tensor:
        """Context view, from `macro_source` output.

        Downsampling is the point here -- it buys ~10 mm of context without
        touching the micro view's resolution. Only the lossless symmetries are
        applied, so the macro stream never resamples twice.
        """
        out = self.cfg.out_px
        return TF.center_crop(apply_dihedral(small, params.dihedral), [out, out])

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
            # (exposure and the illumination field are applied below, so that
            #  white normalisation afterwards sees them and cancels them)
            gains = torch.tensor(params.gains, dtype=torch.float32).view(3, 1, 1)
            image = (image * gains).clamp_(0.0, 1.0)
            # Exposure before noise: the camera's read noise measured the same
            # (~0.018) at both exposures, so darkening first is what makes the
            # dark end correctly noisier in relative terms.
            image = _apply_illumination(image, params)
            if params.noise_sigma:
                image = image.add_(torch.randn_like(image) * params.noise_sigma).clamp_(0.0, 1.0)

        if self.cfg.white_normalize:
            image = normalize_to_paper_white(image, self.cfg.white_percentile, self.cfg.white_floor)
        return image.sub_(self._mean).div_(self._std)


def srgb_to_linear(image: torch.Tensor) -> torch.Tensor:
    """sRGB in [0,1] to linear light. Exposure is multiplicative here, not in sRGB."""
    return torch.where(image <= 0.04045, image / 12.92, ((image + 0.055) / 1.055).pow(2.4))


def linear_to_srgb(image: torch.Tensor) -> torch.Tensor:
    return torch.where(
        image <= 0.0031308, image * 12.92, 1.055 * image.clamp(min=0).pow(1 / 2.4) - 0.055
    )


def _illumination_corners(rng, tilt: float, color_tilt: float) -> torch.Tensor:
    """Per-channel gains at the four corners of the crop.

    One shared luminance gradient (lens vignetting and uneven lighting) plus a
    smaller independent per-channel one (the white balance drifting across the
    frame). Bilinearly upsampled, this gives the smooth low-order field a real
    flat-field shot shows -- not a uniform shift.
    """
    shared = rng.uniform(-tilt / 2, tilt / 2, size=(1, 2, 2))
    per_channel = rng.uniform(-color_tilt / 2, color_tilt / 2, size=(3, 2, 2))
    return torch.from_numpy(1.0 + shared + per_channel).float()


def _apply_illumination(image: torch.Tensor, params: ScanParams) -> torch.Tensor:
    """Camera exposure and a smooth illumination field, in linear light.

    Measured from flat-field shots of the target camera: 3.36 stops between its
    minimum and maximum exposure (10.3x in linear light, though only 2.9x in
    sRGB because gamma compresses it), with vignetting that tilts a single
    224 px crop by ~17% at the dark end and drifts its channel ratios by ~0.18.
    """
    if params.exposure == 1.0 and params.illumination is None:
        return image

    linear = srgb_to_linear(image)
    if params.exposure != 1.0:
        linear = linear * params.exposure
    if params.illumination is not None:
        field = F.interpolate(
            params.illumination.unsqueeze(0),
            size=image.shape[-2:],
            mode="bilinear",
            align_corners=True,
        ).squeeze(0)
        linear = linear * field
    return linear_to_srgb(linear).clamp_(0.0, 1.0)


def normalize_to_paper_white(
    image: torch.Tensor, percentile: float = 99.0, floor: float = 0.25
) -> torch.Tensor:
    """Divide a float crop by its own per-channel paper white.

    Absolute exposure carries no class information -- it is a camera setting --
    so removing it outright beats hoping the augmentation spans it. Measuring
    ink against the substrate is what a densitometer does, and it is what makes
    the reading device-independent; it cancels a per-channel illuminant gain at
    the same time.

    `floor` stops a crop buried in solid ink, whose brightest pixel is still
    dark, from being rescaled wildly.
    """
    flat = image.reshape(image.shape[0], -1)[:, ::4]
    white = torch.quantile(flat, percentile / 100.0, dim=1).clamp(min=floor).view(-1, 1, 1)
    return (image / white).clamp_(0.0, 1.0)


def _shift_chroma(image: torch.Tensor, shift: tuple[int, int]) -> torch.Tensor:
    """Displace the red and blue channels by +/-1 px, as real scanners do."""
    red, blue = shift
    if not red and not blue:
        return image
    image = image.clone()
    image[0] = torch.roll(image[0], red, dims=-1)
    image[2] = torch.roll(image[2], blue, dims=-2)
    return image
