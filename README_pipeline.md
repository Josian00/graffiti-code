# Printing-process classification pipeline (`printpipe`)

A rebuilt training pipeline for classifying printing processes from 2400 dpi
scans. It replaces the crop-extraction and training scripts described under
["Superseded files"](#superseded-files); those are left in place and still run.

```bash
python -m tools.prepare_dataset --out_dir F:/pp_tiles      # once, ~1 h
python -m tools.train --model convnext_tiny --out_dir runs/convnext
python -m tools.evaluate --checkpoint runs/convnext/best.pt --split test
```

Each tool also runs by file path (`python tools/train.py`), from any working
directory. If `conda activate` is unavailable in your shell, call the
interpreter directly:

```bash
C:\Users\josia\anaconda3\envs\bachelorarbeit\python.exe -m tools.train
```

Every setting is a field of a dataclass in [`printpipe/config.py`](printpipe/config.py)
and a `--flag` on all three tools (nested ones are `--data.rotation`).

```bash
python tests/test_pipeline.py        # or: python -m pytest tests/ -q
```

---

## The scale that drives the design

At 2400 dpi one pixel is **10.58 µm**:

| feature | size | pixels |
|---|---|---|
| 1200 dpi printer dot | 21.2 µm | 2.0 |
| inkjet droplet | 20–50 µm | 2–5 |
| offset halftone cell @150 lpi | 169 µm | 16 |
| a 224 px crop | 2.37 mm | ~14 halftone cells |

The discriminative microstructure lives at **2–16 px**, at the very top of the
frequency band. Nothing in the pipeline resizes, blurs or resamples the micro
view unless it has to, and context is obtained by adding a second view rather
than by zooming out the first.

---

## Layout

| file | what it owns |
|---|---|
| [`config.py`](printpipe/config.py) | every tunable, with the reasoning in comments |
| [`labels.py`](printpipe/labels.py) | canonical classes, annotation repair, document-level split |
| [`tiles.py`](printpipe/tiles.py) | ink-mask ROI, tile selection, the memory-mapped store |
| [`data.py`](printpipe/data.py) | dataset, on-the-fly cropping, supervision masks |
| [`augment.py`](printpipe/augment.py) | geometry, colour policy, acquisition nuisances |
| [`overprint.py`](printpipe/overprint.py) | synthetic overprints by multiply blend |
| [`models.py`](printpipe/models.py) | backbone factory, dual-view network |
| [`losses.py`](printpipe/losses.py) | masked BCE and masked asymmetric loss |
| [`metrics.py`](printpipe/metrics.py) | multilabel F1, thresholds, TTA, document pooling |
| [`engine.py`](printpipe/engine.py) | the training loop |
| [`tests/test_pipeline.py`](tests/test_pipeline.py) | the invariants behind each fix below |

---

## What changed, and why

### 1. The split is by document, not by crop

Train, validation and test used to be crops from the *same* 255 scans — a test
crop was the same sheet, print run, ink batch and scanner pass as a training
crop 2 cm away. The reported 0.9962 F1 measured crop-position generalisation,
not document generalisation; the cross-lab inkjet recall of 0.855 is the honest
number.

`labels.assign_splits` groups documents by **printer + substrate** (the filename
without its trailing counter, so `Offset-commercial_01…_17` is one group) and
keeps a whole group on one side of the split. **Expect the headline number to
drop sharply. That is the point** — it is the first number that means anything.

Real overprinted sheets go to validation and test only (see §3).

### 2. Three bugs in the training loop

* **The metric was wrong.** `MulticlassF1Score(num_classes=4)` fed multi-hot
  `(B, 4)` tensors reads the values `0`/`1` as class indices, so classes 2 and 3
  get no support and leave the macro average:

  ```
  MulticlassF1 per-class: [0.915, 0.880, 0.0, 0.0]   <- what was measured
  MultilabelF1 per-class: [0.884, 0.876, 0.905, 0.857]
  ```

  It reads ~0.002–0.02 high, biased toward the easy "label is absent"
  decisions, and it drove early stopping and the LR scheduler. (The numbers in
  the paper come from sklearn's `classification_report`, which is correct — it
  is the split, not that computation, that inflates them.)
* **The scheduler never fired.** `ReduceLROnPlateau` was stepped on the
  *training* F1 from inside the training loop. Training F1 rises monotonically,
  so the learning rate stayed at 1e-4 for the whole run.
* **Model selection ran on the test set.** Early stopping and checkpointing
  used `test_dataset_csv_path` while evaluation reported on the validation set.

Also fixed: average loss divided by sample count instead of batch count;
`Adam(weight_decay=…)` where the paper says AdamW (coupled vs. decoupled decay);
batch size 16 in code against 8 in the paper.

### 3. Crop labels are no longer asserted when they cannot be verified

Labels were per-document but inherited by every crop. 12,900 of 25,400 training
crops (50.8%) came from sheets run through a press twice, and **11,200 (44.1%)**
carried two *distinct* labels — yet a 2.37 mm crop from such a sheet usually
contains only one process — measurably at least ~22% contain no
trace of the second, and by eye closer to half. The model was being trained to
predict "dry toner" from pure offset crops.

Two changes, which work together:

* **Masked loss.** `data.supervision_mask` supervises only what a crop can
  honestly label. A single-process crop licenses all four classes (one present,
  three absent); a crop from an overprinted sheet licenses only the negatives,
  and its uncertain positives are dropped from the loss instead of asserted.
* **Synthetic overprints.** `overprint.py` composites a donor crop's ink onto a
  base crop through the donor's own paper-white-normalised transmittance — a
  **multiply** blend, because ink on paper is subtractive. Label is the union
  and is exact by construction. This fits the data far better than MixUp, where
  the two processes would be alpha-blended across the whole frame rather than
  occupying different regions.

### 4. The annotation file is validated, not silently extended

`F:/PaperDataset+/annotations.csv` contains three corrupted labels:

```
2 ×  HighWet-Offset(Security)Sec     <- "HighSec" pasted into "Wet-Offset(Security)"
1 ×  InDrop-On-Demand-Inkjetkjet     <- "Inkjet"  pasted into "Drop-On-Demand-Inkjet"
```

Because `label_to_idx` was built from `sorted(set(...))`, this yielded **six**
classes instead of four, shifting every column index. (`crop_gui.py:107` guards
with `if len(unique_classes) < 4`, which only triggers when there are too *few*.)

`labels.load_documents` maps known spellings through `_ALIASES`, deduplicates
(18 sheets are labelled `Dry-Toner;Dry-Toner`), and **raises** listing every
offending row if anything is left over.

Validating also turned up a fourth defect: the CSV names
`…(commercial-officeprint)_03.tif` but the file on disk is
`…(commercia-officeprint)_03.tif`. The old script lost that document to a bare
`except Exception`. It is mapped in `_FILENAME_FIXES`.

### 5. Tiles instead of frozen crops

The paper estimates 2,040,000 usable crops; 40,800 were used — **2%**, covering
1.0% of each sheet. Raising the crop count alone would not have helped much,
because the storage model was the bottleneck.

* **Store large tiles, cut crops on the fly.** Each sheet contributes
  `tiles_per_doc` tiles of 1024 px; training cuts a fresh 384 px window from a
  random position on every draw. One tile holds ~410k distinct positions, so a
  crop is essentially never repeated. Default 40 tiles/sheet covers **8.4%** of
  each sheet (8× the old 1.0%) in ~32 GB.
* **One memory-mapped `uint8` array, not per-crop files.** Crops were stored as
  float32 (603 KB each, 15 GB for the training split) and then round-tripped through `ToPILImage()`
  back to uint8 on load, discarding the precision anyway. Measured on this
  machine: PNG tiles decode at ~30 ms, capping a worker at ~34 crops/s; a
  memory-mapped window read is microseconds.
* **Selection requires ink coverage *and* detail.** Histogram entropy is
  spatially blind — it cannot distinguish sharp halftone from blurred mush, and
  it rates a flat solid flood as uninformative. A tile is kept when its ink
  coverage is in 3–99% **and** its mean |Laplacian| clears a floor.
* **Candidates come from a grid, chosen at random among those passing.** The old
  `while saved < crops_per_image` rejection loop had no iteration cap and could
  spin forever. Ranking by detail was also rejected: these sheets mix photos,
  solid patches, gratings and text, and ranking would fill the store with fine
  gratings, making artwork content — which is confounded with process — easier
  to key on than the print.
* **The ROI is measured, not hard-coded.** `(1000, 1000, 18500, 26000)` silently
  misbehaves on any differently sized scan. `tiles.detect_roi` finds the sheet
  by *brightness*: several scans have a black scanner-background band at the
  right and bottom edge that an ink-seeking bounding box swallows whole.

### 6. Rotation no longer destroys the crop

`RandomRotation([0, 360])` ran on the finished 224 px crop with the default
**nearest-neighbour** interpolation and zero fill. Measured:

```
 5° →  3.99% of the crop is black padding      45° → 17.10%
15° → 10.10%                                   averaged over a uniform draw → 11.74%
```

So **~12% of every training crop was pure black** — maximally out of
distribution on scans of white paper, worth −2.1σ after normalisation — and
nearest-neighbour resampling aliased exactly the 2–16 px band that carries the
signal.

Rotation now happens on an oversized **384 px** window (384 > 224·√2, so padding
can never enter) with **bicubic** interpolation, followed by a centre crop to
224. The eight flip/90° symmetries are applied separately because they are
pixel-exact and free.

`--data.rotation dihedral` restricts to those eight only. Worth running as a
comparison arm: it preserves halftone **screen angle**, which is itself a
process cue (offset uses standard 15/45/75° screens, inkjet is stochastic),
whereas free rotation trades that away for handheld/magnifier invariance.

### 7. Colour is deliberately made uninformative

`ColorJitter(0.3, 0.3, 0.3, 0.3)` rotated hue by up to **±108°**, turning cyan
into magenta — while *also* leaving absolute colour usable enough to shortcut
on. Both halves were wrong, and they pull in opposite directions.

Absolute colour really is a shortcut here: artwork and process are confounded in
this dataset (the Polymer/Offset sheets are printed entirely in cyan), so
"cyan ⇒ offset" scores well and transfers badly.

`--data.color_policy` picks the arm:

* **`decorrelate` (default)** — random channel permutation (p 0.5), random
  *global* hue rotation (p 0.5, full range) and random grayscale (p 0.2). These
  leave every edge, dot and halftone cell **pixel-exact** while making absolute
  colour uninformative, so the model has to use microstructure. Mild scanner
  jitter is applied on top.
* **`scanner`** — mild, realistic acquisition variation only: brightness and
  contrast ±0.08, saturation ±0.05, hue ±0.02, per-channel gain ±0.05. This is
  the range two scanners actually differ by.
* **`gray`** — grayscale throughout; the strict structure-only diagnostic.

If `decorrelate` lands close to `scanner` on a document-level split, the models
are reading microstructure. If it collapses, they were leaning on colour.

### 8. Augmentations that model the acquisition

These target the cross-lab and mobile gap directly, and are applied with one
shared parameter set per sample — both views are one sheet through one scanner,
so they must agree on white balance, focus and noise.

| | |
|---|---|
| sensor noise | σ ∈ [0.005, 0.02], after float conversion, before normalise (was commented out) |
| defocus / MTF | Gaussian blur σ ∈ [0, 0.6], p 0.2 — the likeliest cause of the inkjet cross-lab drop |
| JPEG | quality 60–100, p 0.15 — training scans are TIFF, phone photos never are |
| scale jitter | ±10% at native resolution, p 0.15 — slightly different effective dpi |
| chromatic misregistration | R/B shifted ±1 px, p 0.2 |

### 9. Dual-view: microstructure and context, neither at the other's expense

`MultiViewNet` runs two co-located views and classifies the concatenated
features:

* **micro** — 224 px at native resolution (2.37 mm): the ink microstructure.
* **macro** — the whole 1024 px tile band-limited down to 224 (~9.5 mm): layout
  and overarching structure.

A single resized crop cannot provide both — buying context by zooming out
destroys the 2–16 px band. The backbone is shared by default (the views are
folded into the batch dimension, so it is one forward pass and no extra
parameters); `--share_backbone false` gives each view its own.

Free rotation applies to the micro view only. The macro view gets the dihedral
transform alone, so the context stream never resamples twice.

### 10. Loss and decision rule

* **`pos_weight` is now negatives/positives per class**, clipped to [1, 10]. The
  old `total / (num_classes × count)` is a class-frequency ratio, not the ratio
  the argument is defined as.
* **Asymmetric loss by default** (`--loss asl`). Most entries in a 4-class
  multi-label matrix are easy negatives; ASL down-weights them and discards the
  most confident outright. `--loss bce` is the masked weighted-BCE baseline —
  use it if you want to attribute gains to the data changes alone.
* **Per-class thresholds**, tuned on validation, replacing a fixed 0.5. Tuned on
  `val` and applied unchanged to `test`, so test involves no fitting.
* **TTA over the 8 dihedral transforms** at evaluation (`--tta false` to skip).
  Lossless, so it adds information without distorting the microstructure.
* **Document-level metrics are reported alongside crop-level ones.** Pooling
  crop probabilities per sheet is the decision an examiner actually makes, and
  the document label is reliable where the per-crop label is not. The
  overprinted sheets are also reported as their own subset.

### 11. Training efficiency and the schedule

The old loop achieved ~130 crops/s on a pipeline where a *single* thread can
produce ~190 — the GPU was waiting on the loader.

Measured on this machine (ConvNeXt-tiny, batch 32, 100 steps after warm-up):

| configuration | samples/s | images/s | ms/step |
|---|---|---|---|
| **defaults** (8 workers, bf16, dual view) | **182.3** | 364.6 | 176 |
| 1 worker *(the old setting)* | 38.9 | 77.9 | 822 |
| 8 workers, AMP off | 8.7 | 17.5 | 3665 |
| single view (`--data.dual_view false`) | 318.5 | 318.5 | 100 |

A synthetic GPU-only step (no loader at all) takes 172 ms against the 176 ms
the full pipeline achieves, so the loader now keeps the GPU fed and further
augmentation work would buy nothing. The default 40,000-step budget is ~2 h.

**Do not turn AMP off on this card.** The 21x gap is not compute: peak
allocation is 4.11 GB with bfloat16 against 6.97 GB without, i.e. 87% of the
8 GB card, and the allocator thrashes. AMP is what makes this batch size
viable, not a 2x optimisation on top of it.

* `num_workers=8` (12 threads available), `persistent_workers`,
  `prefetch_factor=4`, and `torch.set_num_threads(1)` inside workers so they do
  not oversubscribe each other.
* **bfloat16 autocast** — supported on this RTX 3070, and no `GradScaler` needed.
* **`channels_last`** for the convolutional backbones.
* **Class counts come from the CSV.** `calculate_weights` used to walk the whole
  dataset through `__getitem__`, loading *and augmenting* 25,400 crops just to
  count labels — about two minutes of waste at the start of every run.
* **State dict only.** The old loop also pickled the entire model object to the
  F: drive on every improvement.
* `--compile_model true` is available but off by default; compile time rarely
  pays back on runs of this length.

Schedule: **AdamW**, cosine decay with linear warmup, **layer-wise LR decay**
(0.75) with a 10× head rate, and weight **EMA** (which is what gets evaluated
and saved).

Stopping is **step-based** — once crops are cut on the fly an "epoch" is an
arbitrary number of draws. The budget is `max_steps`, with early stopping on
validation macro-F1 using `min_delta`, plus a wall-clock cap (`max_hours`).

---

## Suggested experiments

The defaults are one arm. These are the comparisons worth running, each a single
flag:

```bash
python -m tools.train --data.color_policy scanner      # is the model using colour?
python -m tools.train --data.rotation dihedral         # is screen angle a useful cue?
python -m tools.train --data.dual_view false           # does macro context help?
python -m tools.train --loss bce                       # ASL vs. masked weighted BCE
python -m tools.train --data.overprint_p 0.0           # do synthetic overprints help?
```

---

## Superseded files

Left in place and still working; the new pipeline does not import them.

| old | replaced by |
|---|---|
| `crop_and_save_single_multilabel.py`, `crop_gui.py` | `tools/prepare_dataset.py`, `printpipe/tiles.py` |
| `create_newdataset.py` (`LazyMultiLabelCropDataset`) | `printpipe/data.py` |
| `network_test.py`, `run_training.py` | `tools/train.py`, `printpipe/engine.py` |
| `confusion_matrix_metrics.py` | `tools/evaluate.py`, `printpipe/metrics.py` |
| `init_models.py` | `printpipe/models.py` |

`network_test.py` and `run_training.py` additionally received the §2 bug fixes
in place, so the existing GUI workflow is correct on its own terms. Its
`Test Dataset CSV Path` field is now `Validation Dataset CSV`, matching what it
is actually used for.
