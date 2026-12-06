# Printing-process classification

Deep-learning classifier that identifies how a document was printed from
2400 dpi scans. It is multilabel over four processes — dry-toner xerography,
liquid-toner xerography, wet offset, and drop-on-demand inkjet — so sheets
printed twice can carry more than one label.

The current training pipeline lives in [`printpipe/`](printpipe/) and is run
through [`tools/`](tools/):

```bash
python -m tools.prepare_dataset --out_dir F:/pp_tiles
python -m tools.train --model convnext_tiny --out_dir runs/convnext
python -m tools.evaluate --checkpoint runs/convnext/best.pt --split test
```

See [README_pipeline.md](README_pipeline.md) for the design, configuration and
what changed from the original scripts. The top-level scripts (`main.py`,
`crop_gui.py`, `confidence_map.py`, `gradcam.py`, …) are the earlier tooling
and analysis utilities and still run.
