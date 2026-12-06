"""Stage 1: scans -> document table, document-level split, tile store.

    python -m tools.prepare_dataset --out_dir F:/pp_tiles --tiles_per_doc 40
    python -m tools.prepare_dataset --resplit true     # redo the split only

Runs once. Expect roughly 15 s per scan (the TIFFs decode in ~12 s) and about
3 GB of tile store per 1000 tiles.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run by path or with -m

from printpipe.config import PrepareConfig
from printpipe.labels import (
    CLASSES,
    assign_splits,
    documents_to_frame,
    load_documents,
    substrate_coverage,
)
from printpipe.tiles import DOCUMENTS_TABLE, TILES_TABLE, build_store, read_tiles_table

from tools._cli import from_command_line


def main(cfg: PrepareConfig | None = None) -> None:
    cfg = cfg or from_command_line(PrepareConfig(), __doc__)

    documents = load_documents(cfg.annotations, cfg.scans_dir)
    splits = assign_splits(documents, cfg.split_ratios, cfg.seed)
    print(f"{len(documents)} documents, {len({d.group for d in documents})} printer/substrate groups")

    for split in ("train", "val", "test"):
        chosen = [d for d in documents if splits[d.stem] == split]
        per_class = [int(sum(d.labels[i] for d in chosen)) for i in range(len(CLASSES))]
        overprints = sum(d.is_overprint for d in chosen)
        print(f"  {split:5s} {len(chosen):3d} documents  {overprints:3d} overprinted  per-class {per_class}")

    # Groups, not documents, are what decides whether a class can generalise.
    coverage = substrate_coverage(documents, splits)
    print("\nprinter/substrate groups per class:")
    print(coverage.to_string())
    thin = [name for name in coverage.index if coverage.loc[name, ("groups", "train")] < 3]
    if thin:
        print(
            f"\nWARNING: {', '.join(thin)} train on fewer than 3 printer/substrate groups."
            "\n  Such a class cannot learn substrate-invariant features, and will appear"
            "\n  to degrade during training as it fits the groups it does have."
        )

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    documents_to_frame(documents, splits).to_csv(out_dir / DOCUMENTS_TABLE, index=False)

    if cfg.resplit:
        # Only the split changes, so the tile pixels are left alone: rewriting
        # the column is seconds, rebuilding the 32 GB store is an hour.
        table = read_tiles_table(out_dir)
        table["split"] = table["stem"].map(splits)
        table.to_csv(out_dir / TILES_TABLE, index=False)
        print(f"\nre-split {len(table)} existing tiles in place; pixels untouched")
    else:
        build_store(documents, splits, cfg)


if __name__ == "__main__":
    main()
