"""Dataset: memory-mapped tiles -> augmented, exactly-labelled training views.

Every draw cuts a fresh window from a random position inside a tile, so a crop
is essentially never repeated: one 1024 px tile holds ~410k distinct 384 px
windows. That replaces the old store of 100 frozen crops per sheet.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from .augment import ScanAugment
from .config import DataConfig
from .labels import CLASSES, NUM_CLASSES, labels_of
from .overprint import ink_fraction, overprint
from .tiles import open_store, read_tiles_table


def supervision_mask(labels: np.ndarray, is_overprint: bool) -> np.ndarray:
    """Which classes this crop can honestly supervise.

    A crop from a single-process sheet is fully informative: its one process is
    present and the other three are absent. A crop from an overprinted sheet
    only licenses the *negatives* -- the two processes on the sheet are both
    plausible, but neither is guaranteed to appear in this particular 2.37 mm
    square. Masking the uncertain positives out of the loss is the honest
    alternative to asserting them.
    """
    if not is_overprint:
        return np.ones(NUM_CLASSES, dtype=np.float32)
    return (labels == 0).astype(np.float32)


class TileCrops(Dataset):
    """Crops drawn from the tile store.

    `train=True` draws a random position and augmentation per call and may
    composite a synthetic overprint. `train=False` draws `crops_per_tile`
    deterministic positions per tile with no augmentation, so evaluation is
    reproducible.
    """

    def __init__(
        self,
        cfg: DataConfig,
        split: str,
        train: bool,
        crops_per_tile: int = 1,
        seed: int = 0,
    ):
        self.cfg = cfg
        self.train = train
        self.crops_per_tile = crops_per_tile
        self.seed = seed
        self.augment = ScanAugment(cfg, train=train)

        table = read_tiles_table(cfg.tiles_dir, split)
        self.rows = table["tile"].to_numpy()
        self.labels = labels_of(table)
        self.is_overprint = table["is_overprint"].to_numpy()
        self.stems = table["stem"].to_numpy()
        self.masks = np.stack(
            [supervision_mask(l, o) for l, o in zip(self.labels, self.is_overprint)]
        )

        # Donors for synthetic overprints, indexed by class. Only single-process
        # tiles qualify, so a donor's ink is unambiguously one process.
        single = ~self.is_overprint
        self.donors = {
            c: np.nonzero(single & (self.labels[:, c] == 1))[0] for c in range(NUM_CLASSES)
        }
        self._store: np.ndarray | None = None
        self._rng: np.random.Generator | None = None

    def __len__(self) -> int:
        return len(self.rows) * self.crops_per_tile

    # The memory map and RNG are created lazily so each DataLoader worker gets
    # its own; neither survives being pickled into a worker process.
    def _opened(self) -> np.ndarray:
        if self._store is None:
            self._store = open_store(self.cfg.tiles_dir)
        return self._store

    def _generator(self, index: int) -> np.random.Generator:
        if not self.train:
            return np.random.default_rng([self.seed, index])
        if self._rng is None:
            self._rng = np.random.default_rng()
        return self._rng

    def _tile(self, position: int) -> torch.Tensor:
        """Tile `position` of this split, as a uint8 CHW tensor.

        Copied out of the read-only memory map, which torch cannot wrap safely.
        """
        tile = np.array(self._opened()[self.rows[position]])
        return torch.from_numpy(tile).permute(2, 0, 1)

    def _window_origin(self, tile: torch.Tensor, rng: np.random.Generator) -> tuple[int, int]:
        """Where the oversized micro window starts inside the tile.

        Evaluation draws a position too, but from an index-seeded generator, so
        the `crops_per_tile` crops of one tile differ from each other while
        staying identical between runs.
        """
        span = tile.shape[-1] - self.cfg.rotate_px
        return tuple(int(v) for v in rng.integers(0, span + 1, 2))

    def _window(self, tile: torch.Tensor, origin: tuple[int, int]) -> torch.Tensor:
        size = self.cfg.rotate_px
        y, x = origin
        return tile[:, y : y + size, x : x + size]

    def _pick_donor(
        self, labels: np.ndarray, rng: np.random.Generator
    ) -> tuple[torch.Tensor, int] | None:
        """A tile of a different process to overprint with, if one has ink."""
        present = int(np.argmax(labels))
        candidates = [c for c in range(NUM_CLASSES) if c != present and len(self.donors[c])]
        if not candidates:
            return None

        donor_class = int(rng.choice(candidates))
        donor = self._tile(int(rng.choice(self.donors[donor_class])))
        if ink_fraction(donor[:, ::8, ::8]) < 0.02:
            return None  # nothing to transfer
        return donor, donor_class

    def __getitem__(self, index: int):
        # Several consecutive indices map to one tile; they differ only in the
        # generator they are given, and so in where inside it they land.
        position = index // self.crops_per_tile
        rng = self._generator(index)

        tile = self._tile(position)
        labels = self.labels[position]
        mask = self.masks[position]

        donor = None
        if self.train and not self.is_overprint[position] and rng.uniform() < self.cfg.overprint_p:
            donor = self._pick_donor(labels, rng)
        if donor is not None:
            donor_tile, donor_class = donor
            labels = labels.copy()
            labels[donor_class] = 1.0
            mask = np.ones(NUM_CLASSES, dtype=np.float32)  # synthetic labels are exact

        # Both views take the donor from the same place they take the base, so
        # the overprint the micro view sees is the detail of the one the macro
        # view shows, not an unrelated second composite.
        origin = self._window_origin(tile, rng)
        micro = self._window(tile, origin)
        macro = self.augment.macro_source(tile) if self.cfg.dual_view else None
        if donor is not None:
            micro = overprint(micro, self._window(donor_tile, origin), rng)
            if macro is not None:
                macro = overprint(macro, self.augment.macro_source(donor_tile), rng)

        # One parameter set for both views: they are one sheet through one
        # scanner, so they must agree on white balance, focus and noise.
        params = self.augment.sample(rng)
        views = [self.augment.micro_view(micro, params)]
        if macro is not None:
            views.append(self.augment.macro_view(macro, params))
        views = [self.augment.appearance(view, params) for view in views]

        # Copied, so the returned tensors never alias the shared label arrays.
        return torch.stack(views), torch.from_numpy(labels.copy()), torch.from_numpy(mask.copy()), position


def worker_init(_: int) -> None:
    """Keep workers from oversubscribing the CPU against each other."""
    torch.set_num_threads(1)


def class_counts(cfg: DataConfig, split: str = "train") -> np.ndarray:
    """Positive count per class, read from the table rather than the pixels.

    The old `calculate_weights` walked the entire dataset through `__getitem__`,
    loading and augmenting 25,400 crops just to count labels -- about two
    minutes of pure waste at the start of every run.
    """
    table = read_tiles_table(cfg.tiles_dir, split)
    return table[list(CLASSES)].to_numpy(dtype=np.float32).sum(axis=0)
