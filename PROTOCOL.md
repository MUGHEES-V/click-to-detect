# Protocol

Written on 8 December 2026, before any picture of the dataset went through either network. The commit that adds this file holds the code and the tests and no result. Anything that changed afterwards is listed at the end, next to the first result and never in place of it.

## The data

UAVmulticrop, the dataset of David et al. (2021), Zenodo record 4890370, CC BY 4.0. By the label files it holds 27 sessions, 189 pictures and 16,122 labelled plants: 9 sessions each of maize, sugar beet and sunflower. Each picture is one plot cut out of a drone photo, often rotated, with black padding around it. Each plant in the sown rows has a box. Weeds have none. The dataset stays outside this repo.

## What I had already seen

This repo follows my earlier repo `exg-plant-counter`, which counts the same plants with a vegetation index and no network. Before writing this I had read all of its results: its per-session table for the 11 held-out and the 16 tuning sessions (F1, count error, pass or fail), its protocol, and its notes on where it fails. So I knew beforehand:

- which sessions an index finds easy (young sugar beet, small maize) and which it finds hard (sugar beet and sunflower in late stages, where plants touch along the row, and sessions under hard shadow);
- that weeds are unlabelled and count against a detector;
- that plant sizes in the labels run from about 25 to about 115 pixels;
- the numbers of pictures per session, and the width and height of the pictures, from the label files: from about 1,500 to 4,900 pixels wide and from about 500 to 1,700 pixels high.

I listed the folder of the dataset, which holds one extra file, `table_handcraftpaper.csv`. I did not open it.

I had run no network on any dataset picture. I had run both networks on drawn pictures only, to check that the weights download, that tiling matches whole-picture output, and how long and how large a feature map is.

## The split

The split of `exg-plant-counter`, unchanged and decided from names alone. Within each crop the site names are sorted alphabetically. Sites at positions 0, 2, 4 and so on are for tuning. Sites at positions 1, 3, 5 and so on are held out. All sessions of a site go the same way. The code is `split_of` in `clickdetect/dataset.py`, copied from that repo. This gives 16 tuning sessions and 11 held-out sessions, so the numbers of the two repos sit side by side.

## The method

Two engines share everything except the feature model.

- **dino**: DINOv2 ViT-S/14, last-layer patch tokens, 384 channels.
- **shuffle**: torchvision ShuffleNetV2 x0.5 with ImageNet weights, the output of stage 2 (48 channels, a cell every 8 pixels) or of stage 3 (96 channels, a cell every 16 pixels). Which stage is one of the tuned settings.

Both are frozen: nothing is trained or fine-tuned. For one picture they give one descriptor per cell of a grid. Black padding is filled with the mean colour of the rest before the network sees it, and a cell that is mostly padding is never used.

Steps:

1. **Plant size.** From the clicks and the picture alone. A first pass with `shuffle` stage 2 at the picture's own resolution gives a score map from a classifier fitted on the clicks; the plant size is twice the median distance, over the clicks and 16 directions, at which the score falls to half way between its peak and the background level. It works from one click. Box sizes are never used. This first pass has no tuned settings: they are constants in `clickdetect/detect.py` and I fixed them before any run.
2. **Scale.** The cell side is `step` times the plant size, rounded to a rung of a fixed ladder of scales (quarter octaves), so one set of settings covers plants from 25 to 115 pixels.
3. **Fit.** A ridge-penalised logistic regression on the cells of the clicked picture, fitted by Newton's method in numpy. Positives are the cells at the clicks (and, if `spread` is above zero, the cells within `spread` plant sizes of a click). A real user gives no negatives or few, so they are guessed: 400 cells drawn at random from the usable cells at least 1.5 plant sizes from every click (`neg = random`), or, in the other variant, the 400 cells least like the clicked ones taken from a pool five times as large (`neg = far`), which makes it less likely that an unclicked plant is used as a negative. Channels are standardised with the mean and spread of the clicked picture only, so the classifier carries over to other pictures unchanged.
4. **Score and peaks.** Every cell of every picture gets the classifier's logit. A peak is a cell that is the highest in a round window of radius `nms` / 2 plant sizes and whose logit is at least `thr` times the median logit at the clicked cells. This threshold is relative to the clicks, not absolute. Peaks are thinned so that none are closer than `nms` plant sizes. Each peak is placed with a parabola through its neighbours.

One set of settings per engine for all three crops. Everything that is a size is relative to the plant size estimated from the clicks, so nothing is in pixels except the constants of the size pass, which are in cells.

## Simulated clicks

A click is the centre of a labelled box, handed to the tool as a point. The tool never receives a box, a width or a height.

- **Which picture.** The first picture of the session in file-name order that has at least 20 boxes. If none has, the one with the most boxes.
- **Which plants.** For a seed, one random permutation of that picture's boxes, from `numpy.random.default_rng(seed)`. K clicks are the first K of it, so the clicks for K = 3 are the first three of those for K = 5. If the picture has fewer than K boxes, all of them are clicked.
- **Negatives.** None are given. The tool guesses them as described above, from places away from the clicks, with its own random generator seeded by the same seed.
- **Fitted once per session.** The classifier is fitted on the clicked picture and applied to every picture of the session, the clicked one included. The plant size and the scale from that picture are used for all of them, since the pictures of a session come from one flight.

## Which pictures are scored

Every picture of every session, the clicked one included, so the denominators are those of `exg-plant-counter`: 68 held-out pictures with 6,770 plants, 121 tuning pictures with 9,352 plants. The clicked plants count in the score like any other, and the tool is not told to keep them. For each run I also store the counts per picture, so the same run can be read again without the clicked picture, and I report that beside the main figure.

## Scoring

The scoring of `exg-plant-counter`, copied: a detection is one point. It is right when it lies inside a labelled box, edges included, and each box can be claimed by one detection only, with a maximum matching between points and boxes. Per session, over all its pictures: precision, recall, F1, and count error (detected minus labelled, over labelled).

## Pass marks

A session passes when F1 is at least 0.90 and the count is within 10% of the labelled count. Both must hold. The same marks as `exg-plant-counter`.

With several click seeds a session passes or fails on each seed. I report:

- **the headline**: the number of sessions that pass on a seed, as a mean over the 10 seeds with its smallest and largest value;
- per session: the mean and standard deviation of F1 over seeds, on how many of the 10 seeds it passes, and the smallest and largest count error. I never average a signed count error over seeds, because errors of opposite sign would cancel;
- the number of sessions that pass on all 10 seeds.

A single seed is never a result.

## Tuning

Only on the 16 tuning sessions, separately for each engine, with K = 5 and click seeds 100, 101 and 102. The reported seeds are 0 to 9, so the seeds I tuned on are not the seeds I report.

The score of a setting is the F1 of each session averaged over the 3 seeds and then over the 16 sessions. A coordinate search (`tools/tune.py`) goes through the settings in the order below, tries every value in each grid with the others held, keeps the best, and makes at most two rounds. Ties keep the current value. The start is the default of `Params` in `clickdetect/detect.py`.

| Setting | Grid |
|---|---|
| stage (`shuffle` only) | stage 2 (8 pixels), stage 3 (16 pixels) |
| `step`, cell side over plant size | 0.2, 0.3, 0.45, 0.65, 0.9 |
| `thr`, threshold over the median click logit | 0.15, 0.3, 0.5, 0.7 |
| `nms`, distance between detections over plant size | 0.4, 0.6, 0.8, 1.0 |
| `lam`, ridge penalty | 0.001, 0.01, 0.1, 1 |
| `neg`, how negatives are guessed | random, far |
| `spread`, extra positives around a click, in plant sizes | 0, 0.15, 0.3 |
| `smooth`, Gaussian smoothing of the score map, in cells | 0, 0.7, 1.2 |

Not tuned, fixed: 400 negatives, the exclusion distance of 1.5 plant sizes, and everything in the size pass.

Feature maps are cached on disk (outside the repo, under 8 GB) per picture, engine and rung. Only tuning pictures are put through a network before the freeze.

## The freeze

After the search I may look at overlays of failing tuning sessions, as I did in `exg-plant-counter`, and I may change the method or the grid if the cause is plain and the evidence is from the tuning sessions only. Every such change is listed at the end of this file with what I saw. Then the settings of both engines go into `clickdetect/frozen.json` and are committed together with the tuning results: the search log, the tuning sessions scored with the frozen settings (K = 1, 3, 5, 10, 20, seeds 0 to 9), and the stride analysis below. Then the tuning cache is deleted.

## The questions, and how each is answered

1. **Do more clicks help, and where does it stop?** The curve over K = 1, 3, 5, 10, 20 with seeds 0 to 9, using the settings tuned for K = 5. There is no separate tuning for any other K. I report the mean F1 and the number of passing sessions per K, with their spread over seeds. Held-out and tuning.
2. **Does "the step between patches should be about a third of the spacing between plants" hold here?** On the tuning sessions only, because a sweep on the held-out sessions would be several held-out runs. The spacing of a session is the median distance from a labelled plant to its nearest labelled neighbour, read from the labels for this analysis and never given to the tool. `tools/stride.py` sets the cell side to ρ times that spacing for ρ = 1/6, 1/4, 1/3, 1/2, 2/3 and 1, with everything else as frozen, K = 5, seeds 0 to 9, for both engines, and reports F1 and passing sessions against ρ. The held-out run records the ratio of cell side to spacing that the frozen setting produced, so the two can be compared.
3. **How do the two engines compare?** F1 and passing sessions on the same sessions and seeds, and seconds per megapixel on this CPU.
4. **Speed.** `tools/speed.py` runs after the held-out result is committed. For each held-out session and both engines it times, on the clicked picture and the next one, with models already loaded and nothing cached: the size pass, the features at the final scale, the fit, and the scoring and peaks. Single process, 8 threads, K = 5, seed 0, frozen settings. I report seconds per megapixel (median and range over sessions), the time between the clicks and the result when the features are already computed, and the CPU model read from the system. The extraction times written during the held-out run are kept as well.
5. **Against the vegetation index.** `exg-plant-counter/results/held_out.json` has per-session figures for two variants, index and index-and-rows. I show both beside mine, for the same 11 sessions. The click method is given K labelled clicks per session and the index is given none, so the comparison is between a method with a little supervision and one with none. It says nothing about which idea is better in general.

## The held-out run

Run once, as one invocation of `tools/evaluate.py` after the frozen file is committed: both engines, K = 1, 3, 5, 10, 20, seeds 0 to 9, all 11 sessions. The result is written to `results/held_out.json`, the detected points for K = 5 to `results/held_out_points.json.gz`, and the tool refuses to overwrite an existing held-out file. The pictures in `media/` are drawn from those saved points, from the best and the worst session by a rule fixed here: the held-out session with the highest and the one with the lowest mean F1 over seeds for the `dino` engine, seed 0, first picture of the session. Making them is not a second run. No tuning by hand on any held-out session. If I change anything after seeing the held-out result, the first result stays in the README and the change is reported beside it.

## What this does not test

- The clicks are label-box centres, exact and unhurried. A person's clicks land off centre, and sometimes on a weed.
- No trained detector is run, so there is no comparison with one. The authors of the dataset compare deep learning with a handcrafted method, and this repo does neither of those.
- Scoring is lenient: a point anywhere inside a box counts.
- Weeds are unlabelled, so a detection on a weed counts as wrong.
- 27 sessions, 11 of them held out, and one held-out sunflower session.

## Changes after this was written

All of these were made on 8 and 9 December 2026, after the first commit and before the freeze commit. None of them used a held-out session: no held-out picture has gone through either network.

**A resolution cap for DINO.** In the first pilot on three tuning sessions, DINO at cells of 14 pixels or finer took about a second per megapixel and the feature maps took 15 to 35 MB per picture. I added `MAX_RUNG` in `clickdetect/detect.py`: DINO is never asked for cells finer than about 10 pixels (a scale of 1.41), the fast engine for none finer than 4 pixels. The grid in the table above is unchanged; a `step` that asks for a finer cell gets the finest allowed.

**Cache eviction and a larger cache.** The first DINO search filled the cache past 8 GB. I added eviction of files the current setting does not need (`clickdetect/cache.py`) and restarted from the log, which had kept its first evaluation. Later the cache limit was raised to 15 GB. The final size is in the README.

**A grid edge at the first search.** In the first search both engines ended with several settings on the edge of their grid. For the DINO engine: `step` 0.2 (the lowest), `lam` 1 (the highest), `nms` 1.0 (the highest) and `spread` 0.3 (the highest); for the fast engine `nms` 1.0. The tuning log is in `results/tuning_dino.json` and `results/tuning_shuffle.json`. I added a second stage (`tools/tune.py --extend`) with values beyond the edges, `lam` 3 and 10, `nms` 1.3 and 1.6, and `spread` 0.5, searched again from the chosen point for `lam`, `nms`, `spread` and `thr`. It used tuning sessions only. DINO ran two rounds and the fast engine one pass, because the search had become expensive and each of the last steps was worth little. The mean tuning F1 of the DINO engine went from 0.8604 to 0.8696, 0.8750 and 0.8751 in the last three steps. The fast engine went from 0.7178 to 0.7547 and then 0.7588 when `nms` went to 1.3 and 1.6. The fast engine's gain over the whole stage, 0.041, is not small, and its `nms` of 1.6 still sits on the edge of the extended grid. I stopped there for cost and did not extend again.

**The step of the DINO engine was not extended.** Its best `step`, 0.2, was the lowest of the grid. A finer step cannot help because of the cap above: in 93% of the K = 5 runs on the tuning sessions (149 of 160) the 0.2 setting already lands on the finest rung DINO may use. Going finer would mean raising the cap, and every further doubling of the scale costs about four times the time and memory of the one before, which was more than I could afford on this CPU. So the DINO result is for cells of about 10 pixels, whatever `step` asks for. I do not know if finer cells would be better.

**What I checked on the DINO engine's weak first scores.** After the first round of tuning DINO scored much lower (F1 0.47) than the fast engine (0.72) and I wanted to know whether that was a limit or a fault. On tuning sessions only, from cached feature maps, I checked: that a classifier fitted on clicks scores highest at the cell holding a labelled box centre (the best cell within two cells of the centre was the centre cell or its neighbour, with a mean offset of 0.0 to 0.3 cells in both directions on three sessions and three scales); that no box centre falls on a cell marked as padding (none did); that the cell size agrees with the rung (cells of 19.9 pixels at rung -2, 23.5 at rung -3, as the scale ladder says); and that upscaling is applied by the resize at the cap. I found no fault. The low first score came from settings: the ridge penalty. With `lam` 0.1 and then 1 the DINO engine went to 0.80 and 0.85. DINO is the better engine on the tuning sessions, and the first score was not a limit of DINO.

**What I looked at before the freeze.** Overlays of the first picture of failing tuning sessions with the frozen settings, one simulated user (seed 0): `sugarbeet/2_bucy_2017_1`, `maize/1_selommes_2019_1`, `sunflower/3_auzeville_2019_5` and `maize/3_villedieu_2016_1` for DINO, and the last two of the first three for the fast engine. Three things go wrong, and I did not try to fix any of them. (1) The plant size is under-estimated when the clicked cells sit on one leaf of a large plant, for example 16 pixels in `maize/3_villedieu_2016_1`, where boxes are far larger. The distance between detections is a multiple of that size, so a plant gets several points: the count was 108% too high. (2) Unlabelled weeds that look like seedlings are found, off the rows, in `sunflower/3_auzeville_2019_5`, which counts them as wrong: precision 0.55 and a count 77% too high with recall 0.98. (3) In `sugarbeet/2_bucy_2017_1` nearly every plant is found where it is isolated, and the misses are plants that touch their neighbour. The settings are the ones the search returned.

**The tuning-side run.** `tools/evaluate.py` runs one K at a time so that the cache does not have to hold the pictures of every K at once. This changes nothing in the results.

**After the held-out run.** Nothing. The held-out sessions were run once on 9 December 2026 with the frozen settings, and the result was committed as it came out. No setting, no line of the method and no line of the scoring changed afterwards. The timings, the two example pictures and the README came after it, each in a later commit.
