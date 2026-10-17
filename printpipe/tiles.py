"""Stage 1: turn scans into a memory-mapped tile store.

Why tiles and not crops: the old pipeline froze 100 fixed 224 px crops per
sheet -- 1.15% of the printed area -- into 603 KB float32 files (18.5 GB for
the training set) whose float precision was discarded on load anyway. Here each
sheet contributes `tiles_per_doc` tiles of 1024 px, and training cuts a fresh
224 px view from a random position inside a tile on every single draw. One tile
holds ~410k distinct micro positions, so no crop is ever seen twice.

The store is one uint8 `.npy` memory map rather than per-tile images: decoding
a 1024 px PNG costs ~30 ms, which would cap a worker at ~34 crops/s, whereas a
memory-mapped window read costs microseconds.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from .config import PrepareConfig
from .labels import CLASSES, Document

Image.MAX_IMAGE_PIXELS = None  # these scans are ~19840 x 28063

TILES_ARRAY = "tiles.npy"
TILES_TABLE = "tiles.csv"
DOCUMENTS_TABLE = "documents.csv"


def ink_mask(gray: np.ndarray, paper_white: float, threshold: float) -> np.ndarray:
    """Boolean mask of inked pixels, relative to this scan's own paper white."""
    return gray < paper_white * threshold


def detect_roi(gray: np.ndarray, cfg: PrepareConfig, scale: int = 8) -> tuple[int, int, int, int]:
    """Bounding box of the sheet, as (left, top, right, bottom).

    Replaces the hard-coded (1000, 1000, 18500, 26000) window, which silently
    misbehaves on any scan of a different size and never samples the parts of
    the artwork that fall outside it.

    The sheet is located by brightness, not by ink: several scans have a black
    scanner-background band along the right and bottom edge, which an
    ink-seeking bounding box swallows whole. A row or column counts as sheet
    when enough of it is brighter than a fraction of this scan's paper white,
    which is robust both to that dark background and to heavily inked sheets.
    """
    small = gray[::scale, ::scale]
    paper_white = float(np.percentile(small, cfg.paper_white_percentile))
    bright = small > paper_white * cfg.paper_threshold

    rows = np.nonzero(bright.mean(axis=1) > cfg.paper_line_fraction)[0]
    cols = np.nonzero(bright.mean(axis=0) > cfg.paper_line_fraction)[0]
    if rows.size == 0 or cols.size == 0:
        raise ValueError("could not locate the sheet in this scan")

    margin = cfg.roi_margin_px
    height, width = gray.shape
    left = min(int(cols[0]) * scale + margin, width)
    top = min(int(rows[0]) * scale + margin, height)
    right = max((int(cols[-1]) + 1) * scale - margin, left)
    bottom = max((int(rows[-1]) + 1) * scale - margin, top)
    return left, top, right, bottom


def score_tile(gray_tile: np.ndarray, paper_white: float, cfg: PrepareConfig) -> tuple[float, float]:
    """Return (ink coverage, detail energy) for one candidate tile.

    `detail` is the mean absolute second difference -- a cheap Laplacian. It
    responds to the 2-16 px band the printing process actually lives in, which
    histogram entropy cannot see at all.
    """
    coverage = float(ink_mask(gray_tile, paper_white, cfg.ink_threshold).mean())
    small = gray_tile[::2, ::2].astype(np.float32)
    detail = float(
        np.abs(2 * small[1:-1, 1:-1] - small[:-2, 1:-1] - small[2:, 1:-1]).mean()
        + np.abs(2 * small[1:-1, 1:-1] - small[1:-1, :-2] - small[1:-1, 2:]).mean()
    )
    return coverage, detail


def select_tiles(gray: np.ndarray, cfg: PrepareConfig, seed: int = 0) -> list[tuple[int, int]]:
    """Pick up to `tiles_per_doc` non-overlapping tile origins from one scan.

    Candidates are taken on a grid rather than by rejection sampling: the old
    `while saved < crops_per_image` loop had no iteration cap and could spin
    forever once the no-overlap constraint got tight.

    Among the candidates that pass, the subset is drawn uniformly at random
    rather than by taking the most detailed. These sheets mix photographs,
    solid patches, line gratings and text, and ranking by detail would fill the
    store with fine gratings -- making artwork content, which is confounded
    with process, easier to key on than the print itself.
    """
    left, top, right, bottom = detect_roi(gray, cfg)
    paper_white = float(np.percentile(gray[::8, ::8], cfg.paper_white_percentile))
    size = cfg.tile_px

    passing: list[tuple[int, int]] = []
    for y in range(top, bottom - size + 1, size):
        for x in range(left, right - size + 1, size):
            coverage, detail = score_tile(gray[y : y + size, x : x + size], paper_white, cfg)
            if cfg.min_ink_coverage <= coverage <= cfg.max_ink_coverage and detail >= cfg.min_detail:
                passing.append((y, x))

    if len(passing) > cfg.tiles_per_doc:
        chosen = np.random.default_rng(seed).choice(len(passing), cfg.tiles_per_doc, replace=False)
        passing = [passing[i] for i in chosen]
    return sorted(passing)


def build_store(documents: list[Document], splits: dict[str, str], cfg: PrepareConfig) -> Path:
    """Write tiles.npy, tiles.csv and documents.csv. Returns the output directory."""
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    capacity = len(documents) * cfg.tiles_per_doc
    store = np.lib.format.open_memmap(
        out_dir / TILES_ARRAY,
        mode="w+",
        dtype=np.uint8,
        shape=(capacity, cfg.tile_px, cfg.tile_px, 3),
    )

    rows, written = [], 0
    for doc in tqdm(documents, desc="tiling scans"):
        with Image.open(doc.path) as handle:
            rgb = np.asarray(handle.convert("RGB"))
        # Rec. 601 luma, computed once and reused for ROI, coverage and detail.
        gray = (rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)).astype(np.float32)

        for y, x in select_tiles(gray, cfg):
            store[written] = rgb[y : y + cfg.tile_px, x : x + cfg.tile_px]
            rows.append(
                {
                    "tile": written,
                    "stem": doc.stem,
                    "group": doc.group,
                    "split": splits[doc.stem],
                    "is_overprint": doc.is_overprint,
                    "x": x,
                    "y": y,
                    **{name: doc.labels[i] for i, name in enumerate(CLASSES)},
                }
            )
            written += 1
        del rgb, gray

    store.flush()
    pd.DataFrame(rows).to_csv(out_dir / TILES_TABLE, index=False)
    print(f"wrote {written} tiles ({written * cfg.tile_px ** 2 * 3 / 1e9:.1f} GB) to {out_dir}")
    return out_dir


def open_store(tiles_dir: str | Path) -> np.ndarray:
    """Open the tile array read-only. Call this inside each DataLoader worker."""
    return np.load(Path(tiles_dir) / TILES_ARRAY, mmap_mode="r")


def read_tiles_table(tiles_dir: str | Path, split: str | None = None) -> pd.DataFrame:
    frame = pd.read_csv(Path(tiles_dir) / TILES_TABLE)
    return frame if split is None else frame[frame.split == split].reset_index(drop=True)
