"""Canonical classes, annotation repair, and the document-level split.

Two things live here because they are the same concern -- deciding what a
*document* is and what it is labelled:

* `load_documents` parses the annotation CSV, repairs the known typos, and
  refuses to continue if an unknown label appears (the old code silently grew
  the class set from 4 to 6, shifting every column index).
* `assign_splits` groups documents by printer+substrate so the same
  printer/paper combination never straddles train and test.
"""

from __future__ import annotations

import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# Canonical class order. Index i here is column i of every label vector and
# every model output, so this tuple must never be reordered.
CLASSES = (
    "Dry-Toner-Xerography",
    "Liquid-Toner-Xerography",
    "Wet-Offset(Security)",
    "Drop-On-Demand-Inkjet",
)
SHORT_NAMES = ("Dry-Toner", "Liquid-Toner", "Offset", "Inkjet")
NUM_CLASSES = len(CLASSES)

# Every spelling seen in the annotation files, mapped onto CLASSES.
# The first group is the dataset's own consistent misspelling plus three
# corrupted rows (a label was pasted into the middle of another one).
# The second group is the short naming scheme used by the older CSVs.
_ALIASES = {
    "Dry-Toner-Xerograhy": "Dry-Toner-Xerography",
    "HighWet-Offset(Security)Sec": "Wet-Offset(Security)",
    "InDrop-On-Demand-Inkjetkjet": "Drop-On-Demand-Inkjet",
    "Elektrophoto": "Dry-Toner-Xerography",
    "Elektrophoto(Indigo)": "Liquid-Toner-Xerography",
    "HighSec": "Wet-Offset(Security)",
    "Inkjet": "Drop-On-Demand-Inkjet",
}

# The annotation CSV misspells one filename; the scan on disk is the authority.
# The old crop script lost this document to a bare `except Exception`.
_FILENAME_FIXES = {
    "Elektrophoto-Elektrophoto-(commercial-officeprint)_03.tif":
        "Elektrophoto-Elektrophoto-(commercia-officeprint)_03.tif",
}

# A trailing counter (and an occasional trailing "+") distinguishes repeated
# prints of one printer/substrate combination: "Offset-commercial_01" ..
# "Offset-commercial_17" are one group.
_COUNTER = re.compile(r"[-_]\d+\+?$|\+$")


@dataclass(frozen=True)
class Document:
    """One scanned sheet."""

    path: Path
    stem: str
    group: str  # printer + substrate; the unit the split works on
    classes: tuple[str, ...]  # deduplicated, canonical
    labels: np.ndarray  # multi-hot, shape (NUM_CLASSES,), float32

    @property
    def is_overprint(self) -> bool:
        return len(self.classes) > 1


def canonical(raw: str) -> str:
    """Map one annotation token onto a canonical class name."""
    token = raw.strip().replace(" ", "")
    token = _ALIASES.get(token, token)
    if token not in CLASSES:
        raise KeyError(token)
    return token


def group_key(stem: str) -> str:
    """Printer + substrate identity, i.e. the filename without its counter."""
    return _COUNTER.sub("", stem)


def load_documents(annotations_csv: str | Path, scans_dir: str | Path) -> list[Document]:
    """Parse the annotation CSV and validate that it describes exactly CLASSES.

    Raises ValueError listing every offending row rather than silently
    inventing extra classes.
    """
    annotations_csv, scans_dir = Path(annotations_csv), Path(scans_dir)
    frame = pd.read_csv(annotations_csv, header=None, names=["file", "classes"])

    documents: list[Document] = []
    problems: list[str] = []
    for row in frame.itertuples(index=False):
        try:
            # dict.fromkeys deduplicates while keeping order: 18 documents are
            # annotated "Dry-Toner;Dry-Toner" for a sheet printed twice by the
            # same process, which is one class, not two.
            names = tuple(dict.fromkeys(canonical(part) for part in str(row.classes).split(";")))
        except KeyError as unknown:
            problems.append(f"  {row.file}: unknown label {unknown}")
            continue

        labels = np.zeros(NUM_CLASSES, dtype=np.float32)
        for name in names:
            labels[CLASSES.index(name)] = 1.0
        filename = _FILENAME_FIXES.get(str(row.file), str(row.file))
        stem = Path(filename).stem
        documents.append(
            Document(scans_dir / filename, stem, group_key(stem), names, labels)
        )

    if problems:
        raise ValueError(
            f"{annotations_csv} contains labels outside the canonical class set.\n"
            + "\n".join(problems)
            + f"\nExpected one of: {', '.join(CLASSES)}\n"
            "Add a spelling to printpipe.labels._ALIASES or fix the CSV."
        )

    found = {name for doc in documents for name in doc.classes}
    if found != set(CLASSES):
        raise ValueError(f"expected classes {set(CLASSES)}, annotations only cover {found}")

    missing = [str(doc.path) for doc in documents if not doc.path.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} annotated scans are missing, e.g. {missing[:3]}")
    return documents


def assign_splits(
    documents: list[Document],
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 0,
) -> dict[str, str]:
    """Assign each document a split, grouped by printer+substrate.

    Two rules:

    * A whole group goes to one split, so the same printer/paper combination
      never appears on both sides. Without this, "generalisation" only measures
      whether the model can read a different 2 mm square of the same sheet.
    * Overprinted documents go to validation and test only. Their per-crop
      labels are unreliable (a crop from a two-process sheet usually contains
      one process), so they are a held-out measure of overprint detection
      rather than a source of noisy training targets. Training sees exact
      overprints synthesised from single-process sheets instead -- see
      `printpipe.overprint`.

    Returns a {document stem: split} mapping.
    """
    single, over = defaultdict(list), defaultdict(list)
    for doc in documents:
        (over if doc.is_overprint else single)[doc.group].append(doc)

    rng = random.Random(seed)
    assignment: dict[str, str] = {}

    def allocate(groups: dict[str, list[Document]], splits, weights) -> None:
        # Stratify by class combination so each split sees every process.
        by_combination = defaultdict(list)
        for key, docs in groups.items():
            by_combination[docs[0].classes].append(key)

        for keys in by_combination.values():
            # Groups hold anywhere from 1 to 22 documents, so hand out the
            # large ones first and always to whichever split is furthest below
            # its quota. Balancing group counts instead leaves classes with a
            # handful of documents in a split.
            keys = sorted(keys, key=lambda k: (-len(groups[k]), k))
            total = sum(len(groups[k]) for k in keys)
            quota = [total * w / sum(weights) for w in weights]
            given = [0.0] * len(splits)
            order = list(range(len(splits)))
            rng.shuffle(order)  # break ties differently in each bucket

            for key in keys:
                pick = max(order, key=lambda i: quota[i] - given[i])
                given[pick] += len(groups[key])
                for doc in groups[key]:
                    assignment[doc.stem] = splits[pick]

    allocate(single, ("train", "val", "test"), ratios)
    allocate(over, ("val", "test"), (0.5, 0.5))
    return assignment


def documents_to_frame(documents: list[Document], splits: dict[str, str]) -> pd.DataFrame:
    """The document table every later stage reads."""
    return pd.DataFrame(
        {
            "stem": [d.stem for d in documents],
            "path": [str(d.path) for d in documents],
            "group": [d.group for d in documents],
            "split": [splits[d.stem] for d in documents],
            "is_overprint": [d.is_overprint for d in documents],
            **{name: [d.labels[i] for d in documents] for i, name in enumerate(CLASSES)},
        }
    )


def labels_of(frame: pd.DataFrame) -> np.ndarray:
    """Multi-hot label matrix from a document or tile table."""
    return frame[list(CLASSES)].to_numpy(dtype=np.float32)
