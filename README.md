# click-to-detect

[![tests](https://github.com/MUGHEES-V/click-to-detect/actions/workflows/test.yml/badge.svg)](https://github.com/MUGHEES-V/click-to-detect/actions/workflows/test.yml)

You click 5 to 20 plants of one kind in a drone picture of a crop field, and the tool marks every other plant like them. Nothing is trained per field and no GPU is needed. A frozen public model describes every patch of the picture once, the clicks become the positive examples for a tiny classifier that is fitted in under a second, and the peaks of its score map are the detections.

With 5 clicks and the DINOv2 engine, F1 is 0.955 to 0.990 on the 5 best of 11 held-out sessions of a public dataset, with the count off by 1.7% to 8.6% on average. Seven of the 11 sessions meet my pass marks on an average click seed, and the other four do not. With the small, fast engine the figure is 1.7 of 11. All of this is below, with the clicks that were used, the sessions that fail, and a comparison with a method that is given no clicks.

| Worked: sugar beet, 83 of 84 plants found | Weakest session: maize seedlings, 205 of 251 found |
|---|---|
| ![Sugar beet plants with a red dot on each, and two yellow rings for clicks](media/works.jpg) | ![Thin maize seedlings in a row, most of the labelled boxes with a red dot and a few without](media/fails.jpg) |

Red dots are detections, yellow rings are clicks (only those that fall in the cut-out), white boxes are the dataset's labels. Both are cut-outs of the first picture of a held-out session, drawn from the saved points of the held-out run, DINOv2 engine, 5 clicks, seed 0. The sessions are `sugarbeet/3_charmont_2017_1`, the best of the 11 by mean F1, and `maize/2_pleinefougeres_2019_1`, the worst. The counts are for the whole picture each cut-out comes from. This is a public rebuild of a method I have used in client work, on public data. No client code or data is in it.

## The result in one table

Dataset: UAVmulticrop (David et al. 2021), 27 sessions of maize, sugar beet and sunflower. A session passes when F1 is at least 0.90 and the count is within 10% of the labelled count; these are the marks of my earlier repo [exg-plant-counter](https://github.com/MUGHEES-V/exg-plant-counter), and the split is the same, so its numbers sit next to these. Each simulated user clicks 5 plants, and I ran 10 click seeds. The click columns give the number of sessions that pass on one seed, as a mean over the seeds with the lowest and highest in brackets.

| | Sessions | Pictures | Plants | DINOv2: sessions that pass per seed | ShuffleNetV2: sessions that pass per seed | Index: sessions that pass | Index and rows: sessions that pass |
|---|--:|--:|--:|--:|--:|--:|--:|
| Held-out sessions | 11 | 68 | 6,770 | 7.0 of 11 (5 to 8) | 1.7 of 11 (0 to 3) | 6 of 11 | 7 of 11 |
| Tuning sessions | 16 | 121 | 9,352 | 5.9 of 16 (4 to 8) | 1.1 of 16 (0 to 2) | 4 of 16 | 5 of 16 |

The click method is given 5 labelled clicks per session and the two index columns are given none. They are different amounts of help, so this is not a contest between two ideas.

On the held-out sessions DINOv2 passes about as many sessions as the index does (7.0 against 6 and 7), but not the same ones. It finds the large sugar beet that the index misses (`sugarbeet/3_charmont_2017_1`, F1 0.990 against 0.693, and `sugarbeet/3_charmont_2018_2`, 0.973 against 0.506) and does worse than the index on some maize (`maize/1_thenay_2017_1`, 0.898 against 0.972). On the tuning sessions it passes 5.9 of 16 against 4 and 5. Only 3 of the 11 held-out sessions pass on every one of the 10 seeds. The small engine is far behind: 1.7 of 11.

## How it works

1. **Features.** A frozen model gives one descriptor per cell of a grid laid over the picture. The `dino` engine is DINOv2 ViT-S/14, 384 channels. The `shuffle` engine is the ImageNet ShuffleNetV2 x0.5 of torchvision, stage 2 (48 channels, a cell every 8 pixels). Padding is filled with the mean colour before the model sees it, and cells that are mostly padding are never used. Large pictures are cut into tiles with a margin and stitched.
2. **Plant size, from the clicks.** A first pass with the small network at the picture's own resolution fits a classifier on the clicks. The plant size is twice the median distance at which its score falls half way from its peak to the background. It works from one click and never sees a box size.
3. **Scale.** The cell side is `step` times the plant size, rounded to a rung of a ladder of scales (quarter octaves). No setting is in pixels, so one set of settings served every session; the estimated plant sizes ran from 16 to 68 pixels.
4. **Classifier.** Ridge logistic regression in numpy, fitted on the cells under the clicks. A real user gives no negatives, so 400 are guessed from the usable cells at least 1.5 plant sizes from every click. It is fitted on one picture and applied to the others unchanged.
5. **Peaks.** A peak is the highest cell in a window, above a threshold that is a fraction of the median score at the clicks, and no two are closer than `nms` plant sizes. It is placed with a parabola through its neighbours.

The settings of each engine are in [`clickdetect/frozen.json`](clickdetect/frozen.json). I chose them on the 16 tuning sessions, with click seeds that I do not report.

## How it was tested

The order is in the commit history:

1. [`PROTOCOL.md`](PROTOCOL.md), the code and the tests were committed before any picture of the dataset went through either network. The protocol fixes the split, how the clicks are simulated, the scoring, the pass marks and the tuning grid, and says what I had already seen: I had read the per-session results of exg-plant-counter first, so I knew which sessions are hard for an index. In that earlier work I had also looked at one picture of the held-out session `sugarbeet/3_charmont_2017_1` with its boxes drawn, before its split was written; that repo says so, and it applies here too.
2. The settings and the tuning results were committed before the held-out run.
3. The 11 held-out sessions were run once, both engines, K = 1, 3, 5, 10 and 20, seeds 0 to 9, and the result was committed as it came out. No setting, no line of the method and no line of the scoring changed afterwards.
4. The timings were measured after that and committed on their own.

A click is the centre of a labelled box, handed to the tool as a point. For one seed, the clicks are the first K of a random order of the boxes of one picture: the first picture of the session with at least 20 boxes. The classifier is fitted on that picture and applied to every picture of the session, the clicked one included, and the clicked plants count in the score like any other. Without the clicked picture the mean F1 is 0.923 for DINOv2 and 0.813 for the small engine, against 0.923 and 0.818 with it.

Scoring is the scoring of exg-plant-counter: a detection is a point, right when it lies inside a labelled box, each box claimed once, by a maximum matching. A session is scored over all its pictures.

## Held-out sessions

Sorted by the DINOv2 mean F1. The index columns are the results of exg-plant-counter on the same sessions (copied into `results/`). For the click engines, F1 is the mean over the 10 seeds with its standard deviation, "seeds that pass" is out of 10, and the count error is given as its lowest and highest value over the seeds, because errors of opposite sign would cancel in a mean.

| Session | Pictures | Plants | Index: F1 | count | | Index and rows: F1 | count | | DINOv2: F1 (mean, sd) | seeds that pass | count error, lowest to highest | ShuffleNetV2: F1 (mean, sd) | seeds that pass | count error, lowest to highest |
|---|--:|--:|--:|--:|---|--:|--:|---|--:|--:|--:|--:|--:|--:|
| `sugarbeet/3_charmont_2017_1` | 8 | 669 | 0.693 | -46.5% | **fail** | 0.682 | -47.8% | **fail** | 0.990, 0.008 | 10 of 10 | -6% to +0% | 0.790, 0.062 | 0 of 10 | -46% to -16% |
| `sugarbeet/1_charmont_2018_1` | 7 | 556 | 0.980 | -1.1% | pass | 0.984 | -2.2% | pass | 0.979, 0.008 | 10 of 10 | -6% to +1% | 0.883, 0.053 | 3 of 10 | -32% to +1% |
| `sugarbeet/2_memmie_2017_2` | 6 | 679 | 0.974 | -1.0% | pass | 0.974 | -1.0% | pass | 0.977, 0.014 | 10 of 10 | -9% to -1% | 0.872, 0.072 | 2 of 10 | -47% to +9% |
| `sugarbeet/3_charmont_2018_2` | 8 | 647 | 0.506 | -65.5% | **fail** | 0.492 | -66.8% | **fail** | 0.973, 0.014 | 9 of 10 | -11% to +1% | 0.804, 0.049 | 0 of 10 | -42% to +45% |
| `sugarbeet/1_memmie_2017_1` | 6 | 667 | 0.986 | -1.8% | pass | 0.986 | -1.8% | pass | 0.955, 0.008 | 8 of 10 | +5% to +12% | 0.939, 0.029 | 6 of 10 | -21% to -1% |
| `sugarbeet/1_memmie_2018_1` | 6 | 602 | 0.964 | -0.2% | pass | 0.966 | -0.5% | pass | 0.942, 0.029 | 9 of 10 | -20% to +4% | 0.906, 0.035 | 4 of 10 | -16% to +29% |
| `sunflower/3_riviere_2017_1` | 8 | 634 | 0.736 | +11.8% | **fail** | 0.759 | +4.6% | **fail** | 0.921, 0.019 | 6 of 10 | -23% to +0% | 0.807, 0.041 | 0 of 10 | +1% to +56% |
| `maize/3_menainville_2016_1` | 6 | 620 | 0.905 | +5.3% | pass | 0.930 | -1.6% | pass | 0.901, 0.014 | 2 of 10 | -18% to -1% | 0.778, 0.031 | 0 of 10 | -31% to -9% |
| `maize/1_thenay_2017_1` | 6 | 617 | 0.972 | -2.3% | pass | 0.955 | -5.8% | pass | 0.898, 0.050 | 4 of 10 | -24% to +43% | 0.811, 0.068 | 2 of 10 | -27% to +70% |
| `maize/2_castetis_2019_1` | 5 | 575 | 0.859 | -10.1% | **fail** | 0.876 | -14.6% | **fail** | 0.808, 0.062 | 0 of 10 | -43% to -1% | 0.736, 0.072 | 0 of 10 | -33% to +9% |
| `maize/2_pleinefougeres_2019_1` | 2 | 504 | 0.879 | +1.8% | **fail** | 0.903 | -6.8% | pass | 0.807, 0.070 | 2 of 10 | -38% to +25% | 0.674, 0.090 | 0 of 10 | -51% to +29% |

Over all 68 held-out pictures the index-and-rows variant has pooled F1 0.877 and the index variant 0.871.

## Tuning sessions

These were used to choose the settings, so they flatter the method if anything.

| Session | Pictures | Plants | Index: F1 | count | | Index and rows: F1 | count | | DINOv2: F1 (mean, sd) | seeds that pass | count error, lowest to highest | ShuffleNetV2: F1 (mean, sd) | seeds that pass | count error, lowest to highest |
|---|--:|--:|--:|--:|---|--:|--:|---|--:|--:|--:|--:|--:|--:|
| `sunflower/3_auzeville_2018_2` | 3 | 560 | 0.492 | +168.2% | **fail** | 0.578 | +110.4% | **fail** | 0.988, 0.004 | 10 of 10 | -3% to +4% | 0.771, 0.137 | 0 of 10 | -32% to +265% |
| `sunflower/2_auzeville_2019_3` | 12 | 657 | 0.815 | -23.6% | **fail** | 0.809 | -24.3% | **fail** | 0.954, 0.019 | 7 of 10 | -15% to -2% | 0.813, 0.060 | 0 of 10 | -32% to +88% |
| `sunflower/2_auzeville_2018_1` | 3 | 596 | 0.929 | -7.4% | pass | 0.929 | -7.9% | pass | 0.934, 0.012 | 2 of 10 | -16% to -5% | 0.865, 0.054 | 3 of 10 | -42% to +33% |
| `sunflower/1_terres_inovia_2019_1` | 4 | 385 | 0.948 | -6.0% | pass | 0.952 | -6.8% | pass | 0.932, 0.027 | 8 of 10 | -21% to -2% | 0.736, 0.086 | 0 of 10 | -57% to -14% |
| `maize/3_nerac_2016_1` | 8 | 594 | 0.946 | -1.4% | pass | 0.952 | -3.7% | pass | 0.929, 0.018 | 6 of 10 | -17% to +3% | 0.864, 0.026 | 1 of 10 | -27% to +13% |
| `sunflower/2_auzeville_2019_4` | 12 | 603 | 0.746 | -24.4% | **fail** | 0.735 | -26.7% | **fail** | 0.926, 0.024 | 6 of 10 | -25% to +5% | 0.776, 0.057 | 0 of 10 | -42% to +54% |
| `sunflower/1_auzeville_2019_1` | 12 | 578 | 0.888 | -6.4% | **fail** | 0.918 | -13.5% | **fail** | 0.921, 0.030 | 4 of 10 | -15% to +28% | 0.891, 0.025 | 5 of 10 | -22% to +26% |
| `sugarbeet/2_etienne_2017_1` | 6 | 635 | 0.793 | -26.1% | **fail** | 0.782 | -27.7% | **fail** | 0.915, 0.056 | 4 of 10 | -32% to -2% | 0.764, 0.092 | 1 of 10 | -58% to -3% |
| `sugarbeet/3_bucy_2017_2` | 6 | 558 | 0.408 | -74.4% | **fail** | 0.296 | -82.6% | **fail** | 0.892, 0.054 | 2 of 10 | -37% to -1% | 0.740, 0.076 | 0 of 10 | -52% to +114% |
| `sunflower/1_auzeville_2019_2` | 12 | 640 | 0.838 | -4.7% | **fail** | 0.865 | -11.4% | **fail** | 0.875, 0.047 | 5 of 10 | -1% to +49% | 0.833, 0.025 | 0 of 10 | -24% to +43% |
| `maize/1_hermine_2019_1` | 4 | 542 | 0.911 | +8.1% | pass | 0.924 | +1.3% | pass | 0.855, 0.044 | 0 of 10 | -28% to +8% | 0.679, 0.066 | 0 of 10 | -43% to +44% |
| `maize/2_blois_2019_1` | 7 | 579 | 0.868 | +10.2% | **fail** | 0.908 | -4.2% | pass | 0.841, 0.044 | 0 of 10 | -34% to +29% | 0.722, 0.061 | 0 of 10 | -40% to +50% |
| `maize/3_villedieu_2016_1` | 6 | 716 | 0.869 | -5.3% | **fail** | 0.874 | -8.0% | **fail** | 0.829, 0.130 | 2 of 10 | -52% to +109% | 0.676, 0.101 | 0 of 10 | -66% to +115% |
| `maize/1_selommes_2019_1` | 7 | 510 | 0.713 | +61.4% | **fail** | 0.842 | +2.2% | **fail** | 0.808, 0.032 | 0 of 10 | -28% to +13% | 0.610, 0.076 | 0 of 10 | -25% to +62% |
| `sunflower/3_auzeville_2019_5` | 12 | 565 | 0.736 | -32.6% | **fail** | 0.737 | -38.6% | **fail** | 0.801, 0.144 | 3 of 10 | -7% to +194% | 0.630, 0.135 | 0 of 10 | -32% to +306% |
| `sugarbeet/2_bucy_2017_1` | 7 | 634 | 0.930 | -10.4% | **fail** | 0.930 | -10.4% | **fail** | 0.709, 0.088 | 0 of 10 | -61% to -26% | 0.770, 0.123 | 1 of 10 | -62% to -2% |

## Do more clicks help?

The settings were tuned for 5 clicks and used unchanged for every K.

| K | DINOv2: F1 (mean over sessions, sd over seeds) | sessions that pass per seed (lowest to highest) | ShuffleNetV2: F1 | sessions that pass per seed |
|--:|--:|--:|--:|--:|
| 1 | 0.427, 0.072 | 0.5 (0 to 2) | 0.294, 0.053 | 0.0 (0 to 0) |
| 3 | 0.884, 0.020 | 5.3 (3 to 7) | 0.706, 0.040 | 0.4 (0 to 1) |
| 5 | 0.923, 0.009 | 7.0 (5 to 8) | 0.818, 0.014 | 1.7 (0 to 3) |
| 10 | 0.930, 0.007 | 7.3 (6 to 8) | 0.854, 0.014 | 4.0 (3 to 5) |
| 20 | 0.927, 0.007 | 7.5 (6 to 9) | 0.853, 0.012 | 4.4 (3 to 5) |

One click is not enough: F1 is 0.427 with DINOv2. Three clicks bring it to 0.884, five to 0.923, and then it stops: 0.930 at 10 clicks and 0.927 at 20. The number of sessions that pass rises a little more, from 7.0 to 7.3 and 7.5. The small engine needs more: 0.818 at 5 clicks, 0.854 at 10 and 0.853 at 20. On the tuning sessions the curve has the same shape:

| K | DINOv2: F1 (mean over sessions, sd over seeds) | sessions that pass per seed (lowest to highest) | ShuffleNetV2: F1 | sessions that pass per seed |
|--:|--:|--:|--:|--:|
| 1 | 0.403, 0.080 | 0.1 (0 to 1) | 0.310, 0.045 | 0.0 (0 to 0) |
| 3 | 0.840, 0.028 | 3.7 (1 to 6) | 0.697, 0.018 | 0.5 (0 to 2) |
| 5 | 0.882, 0.008 | 5.9 (4 to 8) | 0.759, 0.010 | 1.1 (0 to 2) |
| 10 | 0.896, 0.011 | 6.9 (4 to 10) | 0.800, 0.018 | 1.8 (0 to 4) |
| 20 | 0.896, 0.008 | 6.6 (4 to 9) | 0.803, 0.011 | 1.8 (1 to 4) |

## Is a step of a third of the plant spacing right?

The rule of thumb says the step between patches should be about a third of the spacing between plants. I tested it on the tuning sessions only, with the cell side set to a multiple of the spacing, the spacing being the median distance from a labelled plant to its nearest labelled neighbour (read from the labels for this test and never given to the tool). Everything else is as frozen.

| Cell side / spacing | DINOv2: F1 | passing | sessions where the cell is clamped to the finest allowed | ShuffleNetV2: F1 | passing |
|--:|--:|--:|--:|--:|--:|
| 0.167 | 0.859 | 4.4 (3 to 7) | 5 of 16 | 0.741 | 0.2 (0 to 1) |
| 0.250 | 0.823 | 2.0 (1 to 3) | 0 of 16 | 0.679 | 0.1 (0 to 1) |
| 0.333 | 0.775 | 1.0 (0 to 2) | 0 of 16 | 0.602 | 0.0 (0 to 0) |
| 0.500 | 0.642 | 0.0 (0 to 0) | 0 of 16 | 0.467 | 0.0 (0 to 0) |
| 0.667 | 0.456 | 0.0 (0 to 0) | 0 of 16 | 0.313 | 0.0 (0 to 0) |
| 1.000 | 0.212 | 0.0 (0 to 0) | 0 of 16 | 0.193 | 0.0 (0 to 0) |

Median label spacing of the tuning sessions: 81 px, from 44 to 127.

On this data a third is not enough for either engine. F1 falls steadily as the cell gets bigger, and the best row is the finest one I tried. The frozen settings land at about a seventh of the spacing (0.14 for DINOv2 and 0.13 for the small engine, medians over held-out runs). The DINOv2 row for 1/6 is partly capped, because DINOv2 is never asked for cells finer than its finest allowed rung: in 5 of the 16 sessions the cell was held there. I did not test finer cells for DINOv2, and I do not know if they would be better. The rule is a compromise with cost, since twice the resolution costs about four times the time, and I measured only the accuracy side.

## Speed

Measured on 9 December 2026 on an AMD Ryzen 9 9950X with 8 threads, Windows 11, Python 3.12.10 and torch 2.15.0 (CPU), one process and nothing cached.

| Engine | Features of one picture: seconds per megapixel (median, range) | Size pass: seconds | Fit: seconds | Score and peaks: seconds per megapixel | After the last click, features cached: seconds | One picture from clicks to result: seconds per megapixel |
|---|--:|--:|--:|--:|--:|--:|
| DINOv2 ViT-S/14 | 2.45 (2.28 to 2.61) | 0.15 | 0.20 | 0.024 | 0.25 | 2.62 (2.48 to 2.77) |
| ShuffleNetV2 x0.5 | 0.05 (0.04 to 0.10) | 0.16 | 0.01 | 0.004 | 0.02 | 0.15 (0.13 to 0.21) |

Features dominate. The size pass, the fit and the scoring together are about a quarter of a second for DINOv2 and a few hundredths for the small engine once the features exist, which is the time between the last click and the result when a picture's features are already computed. DINOv2 at the frozen cell size takes about two and a half seconds per megapixel of picture on this CPU, the small network a few hundredths. A plot cut-out of the dataset is 1 to 6 megapixels. During the held-out run, the extraction times written as the features were made had medians of 2.41 seconds per megapixel for DINOv2 (78 extractions, from 1.54 to 2.67) and 0.07 for the small engine (458 extractions, from 0.03 to 0.26), which agrees.

## Where it fails

From overlays of failing tuning sessions, looked at before the settings were frozen (and listed in PROTOCOL.md):

- **The plant size comes out too small.** If the clicks land on one leaf of a large plant, the estimate is a leaf, the minimum distance between detections is a fraction of a plant, and one plant gets several dots. In `maize/3_villedieu_2016_1` the size came out as 16 pixels and the count was 108% too high at worst.
- **Weeds that look like seedlings.** Weeds have no labels, so every one that is found counts as wrong. In `sunflower/3_auzeville_2019_5` precision is 0.55 with recall 0.98.
- **Plants that touch.** Where they touch along the row, nearly every isolated plant is found and the touching ones are merged or missed (`sugarbeet/2_bucy_2017_1`).

On the held-out side the weakest sessions are maize (F1 0.81 to 0.90 for DINOv2, count errors down to -43%). I did not look into why they are weak, so I do not know whether the cause is one of the three above.

## Use it

```
pip install -e ".[torch]"
clickdetect find picture.png --clicks clicks.csv --out out/ --engine dino
```

`clicks.csv` holds one `x,y` pixel position per line, on the first picture, with or without a header. Further pictures can follow the first: they are searched with what was learned from the clicks. For each picture, `out/` gets a CSV with the positions and scores, a GeoJSON file of points, and an overlay picture. If a world file sits next to a picture (`plot.pgw` for `plot.png`), the CSV and the GeoJSON also carry map coordinates. `--engine shuffle` uses the small network. The weights are downloaded once by torch hub and torchvision on first use. Without torch, the package installs and its tests run, and only the two engines need it.

## Run it again

```
pip install -e ".[dev]"
pytest                                           # 58 tests and 1 that needs torch and the weights
```

The dataset is 844 MB from [Zenodo](https://zenodo.org/records/4890370); unpack it and point the tools at it:

```
export CLICKDETECT_DATA=/path/to/UAVmulticrop CLICKDETECT_CACHE=/path/to/a/folder
python tools/tune.py --engine dino --out results/tuning_dino.json
python tools/tune.py --engine dino --extend --out results/tuning_dino.json  # second stage, as I ran it
python tools/tune.py --engine shuffle --out results/tuning_shuffle.json
python tools/tune.py --engine shuffle --extend --out results/tuning_shuffle.json
python tools/evaluate.py --split tune --out results/tune.json
python tools/stride.py --out results/stride.json
python tools/evaluate.py --split held-out --out results/held_out.json    # refuses to overwrite: run once
python tools/speed.py --out results/speed.json
python tools/examples.py --held-out results/held_out.json --out media/
python tools/tables.py                           # every table and number on this page
```

The feature cache of the tuning run grew to 11.4 GB and the held-out run to 3.5 GB, so give it room. The result files behind every number here are in [`results/`](results/).

## What was run

December 2026 on Windows 11 with Python 3.12.10, torch 2.15.0 (CPU), torchvision 0.29.2, NumPy 2.5.4 and OpenCV 5.1.0, on an AMD Ryzen 9 9950X (16 cores, 8 threads used), no GPU.

- The tuning search of both engines on the 16 tuning sessions (69 settings for DINOv2, 46 for the small engine), the tuning sessions scored with the frozen settings, the stride test, one run on the held-out sessions, and the timings.
- `pytest`: 58 tests pass on drawn fields and a fake feature function. One more test runs the real small network and is skipped when torch or its weights are missing; with the weights present it passed here too.
- `clickdetect find` from the command line on two pictures of a tuning session with 5 clicks, both engines: it wrote the CSV, GeoJSON and overlay files. With the DINOv2 engine it took 32.6 seconds for 10.7 megapixels, loading the models included, and marked 173 points on a picture with 178 labelled plants.
- On GitHub Actions the first push ran the tests without torch on Python 3.11 and on 3.13: 58 passed and 1 skipped on both.

## Limits

- The clicks are label-box centres, exact, and drawn from boxes of plants that have labels. A person's clicks land off centre and sometimes on a weed.
- 27 sessions, 11 of them held out, and one held-out sunflower session. Seven of 11 on an average seed is a small sample, and which sessions pass changes with the seed.
- The scoring is lenient: a point anywhere inside a box counts. Weeds have no labels and count as wrong.
- No trained detector was run, so there is no comparison with one. The index results are from a method that was given no clicks.
- The search for settings was stopped for cost. For DINOv2, `step` ended at the finest cell allowed, so I do not know whether finer cells would be better; the last steps of its search were each worth under 0.01 F1 on the tuning sessions. For the small engine the search ended with `nms` at the edge of its grid, and its last stage was worth 0.04 F1 on the tuning sessions.
- The pass marks are mine. A grower who needs the count within 5% would pass fewer sessions.
- The label files hold 16,122 boxes in 189 pictures; I use what the files hold.

## Credits and licence

The code is under the MIT licence.

The dataset is not in this repo. It is UAVmulticrop by Etienne David and co-authors: "Plant detection and counting from high-resolution RGB images acquired from UAVs: comparison between deep-learning and handcrafted methods with application to maize, sugar beet, and sunflower crops", bioRxiv 2021, [doi:10.1101/2021.04.27.441631](https://doi.org/10.1101/2021.04.27.441631). The data is on Zenodo, [record 4890370](https://zenodo.org/records/4890370), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The two pictures in `media/` are cut-outs of pictures from that dataset with detections, clicks and the dataset's boxes drawn on them (changes: cropped, recompressed as JPEG, annotations added). They stay under CC BY 4.0 with the same credit.

DINOv2: Oquab, Darcet, Moutakanni, Vo, Szafraniec, Khalidov, Fernandez, Haziza, Massa, El-Nouby, Assran, Ballas, Galuba, Howes, Huang, Li, Misra, Rabbat, Sharma, Synnaeve, Xu, Jegou, Mairal, Labatut, Joulin and Bojanowski, "DINOv2: Learning Robust Visual Features without Supervision", Transactions on Machine Learning Research, 2024, [arXiv:2304.07193](https://arxiv.org/abs/2304.07193). Code and weights are Apache-2.0 and are fetched by torch hub from `facebookresearch/dinov2`.

ShuffleNetV2: Ma, Zhang, Zheng and Sun, "ShuffleNet V2: Practical Guidelines for Efficient CNN Architecture Design", ECCV 2018, [arXiv:1807.11164](https://arxiv.org/abs/1807.11164). The ImageNet weights come with torchvision (BSD-3-Clause).
