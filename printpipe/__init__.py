"""Printing-process classification pipeline.

Run order:

    python -m tools.prepare_dataset   # scans -> document table + split + tile store
    python -m tools.train             # train a model
    python -m tools.evaluate          # thresholds, TTA, crop- and document-level metrics

See README_pipeline.md for what each stage does and why.
"""
