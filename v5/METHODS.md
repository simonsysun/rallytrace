# How to check the experiment

[English](../README.md) · [简体中文](../README.zh-CN.md) · [CPU detector](fifth.cpp) · [Per-match counts](counts.csv)

## Two ways to run it

From the repository root with Python 3.12, verify the recorded tables and intervals. Only NumPy is required.

```sh
python3 -m pip install numpy
python3 v5/summary5.py
```

To run the detector on your own 16:9 MP4, use Linux with g++ and a fresh output filename.

```sh
python3 -m pip install opencv-python-headless
python3 v5/track.py build
python3 v5/track.py video rally.mp4 positions.csv
```

The CSV gives a frame index starting at zero and coordinates on a 512 × 288 image. The pair `(0, 0)` means the detector abstained. The tracker runs on a single CPU thread. The reader expects a file with a known frame count and decodes it twice. It cannot operate as a live stream.

## What changed

A forehand can send the shuttle back almost along its incoming path. Extrapolation then favors the wrong side of the racket. [V5](fifth.cpp) keeps the previous candidate list. When the incumbent fails its confidence check, it looks for a new heading supported by three earlier detections, a sharp change in velocity and a fresh, bright streak along the new direction. A separate penalty raises the bar for a weak track surrounded by motion. It sees no annotation, sport, identity, audio, prior prediction or network output.

We used heuristic learning to revise the code from failures. The program has no neural inference. Its scoring constants include supervised linear fits inherited from [v4](../v4/README.md). The line count includes comments in the C++ detector and excludes the common reader, Python bindings and evaluation code.

Development used the 6,245 earlier windows and 30,676 more from the previous evaluation, including all Test and Amateur timestamps and samples from tennis and table tennis. We explored score recalibration, seven candidate rerankers, contact and clutter rules, and center adjustments. Unrestricted reranking could displace a correct prediction. We kept the fallback and the clutter check, with the original center estimator. All 80,881 previous timestamps now count as development or compatibility checks. Only the Professional subset was held out from these revisions.

## What was measured

The [source archive](https://github.com/AnInsomniacy/tracknet-series-pytorch/releases/tag/dataset-v1.0.0) has 23 Professional match IDs and 146 clips. They contain 69,092 annotated timestamps. Twenty clips contain a total of 304 frames beyond their last label. We used every label and no unlabeled tail as ground truth. Total rows come from the files in [this inventory](inventory.json), even where the [dataset description](https://hackmd.io/@TUIK/rJkRW54cU) differs. Professional is part of the source's **training split**. It was new to this detector revision. It does not establish an independent test of the network.

Every method receives the identical float32 BGR tensor, including an offline median from up to 99 uniformly spaced frames across the clip, then four consecutive frames ending at the target. We repeat frame zero at the left boundary. The median can include future frames and unlabeled tails. The neural baseline is [RacketVision MS-TrackNetV3](https://github.com/OrcustD/RacketVision) with its released weights, batches of up to eight and the last heatmap. We used float32 tensors with cuDNN TF32 allowed. Both the 0.5 default cut and the 0.2 cut motivated by an earlier Amateur sweep were fixed before scoring. We ran the network while developing on older footage, kept its predictions sealed, and froze both detector and evaluator locally before scoring. No public preregistration.

- A hit is a prediction within four pixels of the annotation, inclusive. F1 in points equals 200 times the number of hits divided by the sum of predictions and visible annotations. A misplaced call counts against both precision and recall. We also report the same calculation at two pixels. The floating-point boundary rule is shared with v4.
- A turn needs three consecutive visible annotations in one clip, none with occlusion code 3. Both steps must be at least three pixels long and the image-plane direction must change by at least 60°. We score the final frame of each triple. Consecutive qualifying frames may belong to one rally. This measures an image-plane event, not a verified racket strike. The remaining eligible triples form the less-than-60° comparison. All annotations remain in overall F1.
- Turn hit rate divides correct four-pixel predictions by all qualifying timestamps. Empty-frame false positive rate divides calls on frames labeled absent by all frames labeled absent. Lower is better for that error rate.
- We pooled integer counts. The paired 95% intervals are percentiles of 10,000 resamples of entire match IDs with replacement, using NumPy default_rng(404). Comparisons beyond the upgrade rule are descriptive. Match IDs may share a venue or event.

## Decision and controls

Before joining predictions to labels we required a positive lower limit on the change in four-pixel F1 versus v4, a higher observed turn hit rate, no observed increase in empty-frame errors and a loss of at most 0.25 points in two-pixel F1. A reliable turn improvement also requires a positive lower limit for that rate. For a default change we additionally required no source to lose over 0.25 four-pixel F1 points on the [old replay](replay.csv). These gates concern two program versions. They do not establish a win over a neural network.

The [summary](summary5.py) reports eight arms. `clutter` and `departure` enable one change at a time. `fixed` raises v4's call margin to 0.25. `matched` takes v4's highest margins until it has exactly as many calls as v5 across the entire dataset, breaking ties by inventory order. It uses the realized call count and serves as a diagnostic only. `net50` and `net20` are the two network thresholds. The trace build must reproduce both production CPU outputs exactly. The full scoring command prints the paired decision counts and verifies coordinate agreement on shared calls.

## Footage overlap

Before scoring, we screened all pairs of the 146 clips against 461 RacketVision badminton recordings and the 55 earlier Test and Amateur clips. Three sampled views per clip, a color-distance test and SIFT matching flagged 251 RacketVision pairs and none from Test or Amateur. A similar view alone cannot identify a rally. Professional match 4 likely shares a broadcast with RacketVision training match 41. The scores suggest different rallies. The screen cannot rule out undiscovered overlap. We kept all 23 matches for the main result. The summary also reruns the analysis without match 4 and without all nine flagged match IDs (1–5, 13, 18, 21, 23).

The [251 flagged pairs](overlap.csv) identify the candidate matches, reference clips, data splits and scores. We took 320 × 180 views from the start, midpoint and 88% position. A pair was flagged if the smallest of nine RMS distances was below 8 or at least 18 middle-view SIFT inliers spanned a convex hull covering 15% of the view. The distance concatenates a 20 × 12 BGR thumbnail and a grayscale high-pass image scaled by 2.25. SIFT used at most 210 features, a 0.72 ratio test and a partial affine fit with a 2.5 pixel threshold. The table includes positives only. Repeating the image screen requires the separate source footage.

## Rebuild the comparison

Use an empty, writable directory for `RALLY_DATA` with at least 70 GB available. Place the original archive there as `badminton.zip` and the [checkpoint](https://huggingface.co/linfeng302/RacketVision-Models/resolve/a3760773233a0988c9605259743fbdd87c59d3a3/checkpoints/balltrack_best.pth) as `balltrack_best.pth`. Observe the original data terms. We ship neither recordings nor model weights. The code checks both digests. Use a CUDA-enabled PyTorch installation for prediction. See [tested versions](../v4/requirements.txt) and [baseline notice](../v4/NOTICE).

```sh
export RALLY_DATA=/path/to/data
python3 -m pip install -r v4/requirements.txt
python3 v5/benchmark.py prepare
python3 v5/benchmark.py predict --output comparison
python3 v5/benchmark.py score --output comparison
python3 v5/summary5.py comparison/counts.csv
```

Run in a fresh copy with assertions enabled. The CPU-only tracker and the published count summary require no checkpoint. For the optional old replay, prepare the complete [v4 inputs](../v4/METHODS.md) in a separate directory, set `RALLY_DATA` to that directory and run `python3 v5/benchmark.py replay --output old`. The public programs reproduce the final detectors and measurements. The exploratory search process is described above.

## What changed in the predictions

The two detectors made 52,383 calls in common. All those coordinates were equal. V5 added 219 calls (135 hits, 57 misplaced and 27 on empty frames) and suppressed 1,010 (300 hits, 301 misplaced and 409 on empty frames). On turns, 119 previously missed frames became hits and five hits became misses. Precision rose from 91.23% to 92.29%, while recall fell from 81.39% to 81.11%. In the remaining 28,626 qualifying fast triples below 60°, hits fell from 25,601 to 25,519.

The neural rows are descriptive comparisons. The training footage may overlap.

| Rule on 69,092 timestamps | F1 within 4 px | Turn hits / 988 | False calls / 9,243 empty |
|---|---:|---:|---:|
| V4 | 86.03 | 387 | 2,311 |
| V4, margin +0.25 | 86.09 | 375 | 2,092 |
| V4, same 52,602 calls as v5 | 86.10 | 372 | 2,061 |
| Departure only | 86.10 | 506 | 2,338 |
| Clutter only | 86.27 | 380 | 1,902 |
| Both changes (v5) | 86.34 | 501 | 1,929 |
| MS-TrackNetV3, 0.5 | 88.23 | 618 | 956 |
| MS-TrackNetV3, 0.2 | 88.45 | 645 | 1,675 |

Most of the overall F1 gain comes from the clutter check. The departure rule alone recovered more turns than the combined detector but produced 27 additional empty-frame errors over v4. Matching v4's call count to v5's gives a 13.06 percentage point turn gap in favor of v5. The matched control uses the full sample once. We did not rematch within the smaller overlap checks.

| Match sample | Labels | Change in F1, v5 minus v4 (95% interval) | Change in turn hit rate, pp (95% interval) |
|---|---:|---:|---:|
| All 23 | 69,092 | +0.31 [0.17, 0.46] | +11.54 [8.46, 14.60] |
| Exclude match 4 | 66,196 | +0.32 [0.18, 0.47] | +11.49 [8.32, 14.62] |
| Exclude nine flagged | 42,133 | +0.20 [0.05, 0.37] | +10.52 [6.56, 14.53] |

V5 gained F1 on 18 matches and lost it on five. At two pixels the pooled score rose from 74.23 to 74.45. The four-pixel gap to the default network was −1.89 points [−2.72, −1.13], and to the 0.2 network −2.11 [−2.78, −1.52]. Both favored the network.

| Previous footage used for development | V4 F1 | V5 F1 |
|---|---:|---:|
| TrackNet tennis | 90.00 | 90.23 |
| Badminton Test | 84.97 | 85.69 |
| Badminton Amateur | 91.17 | 91.24 |
| OpenTTGames table tennis | 97.18 | 97.04 |

V5 passed the upgrade checks. A fresh multi-sport comparison would be needed to draw new conclusions about transfer.

## Could perfect turns close the gap?

As a post-hoc upper bound, leave every other frame unchanged. V5 missed 335 turns without reporting and misplaced another 152. Correcting all 487 increases the hit count by 487 but adds just 335 predictions. Even with ground truth on every turn, four-pixel F1 would reach only **86.95**. This is a calculation, not a measured detector.

```text
200 × (48,546 + 487) / (59,849 visible + 52,602 calls + 335 new calls) = 86.9487
```

## Time on one desktop

We ran [timing5.py](timing5.py) with one AMD Ryzen 7 9700X CPU thread for the programs and an NVIDIA RTX 4070 for the optimized network. These are batch-one latency measurements. The network uses fused convolution and batch normalization with FP16 autocast for timing. Its accuracy above comes from the separate float32 run. Optimized inference should not be assumed to have identical accuracy.

| Method | Prepared input, median / p95 | 600-frame MP4, median [min, max] |
|---|---:|---:|
| V4, CPU | 2.26 / 3.47 ms | 7.04 [6.99, 7.16] s |
| V5, CPU | 2.27 / 3.48 ms | 7.06 [7.00, 7.07] s |
| MS-TrackNetV3, GPU | 8.00 / 8.58 ms | 10.36 [10.34, 10.38] s |

[Individual times](timing.csv) are in nanoseconds. We rotated method order on 24 prepared development windows over five passes and on one 600-frame tennis development clip over three passes. The video timer includes decoding, background sampling, resizing, inference and collecting coordinates in host memory. It excludes model loading, compilation, warm-up and disk writes. A single video does not establish throughput across hardware or sports. The small v4 to v5 difference lies within run-to-run variation.

For timing on your own file, build v5 with `python3 v5/track.py build` and v4 with `(cd v4 && python3 kit.py build)`. Then run `python3 v5/timing5.py rally.mp4 fresh-times.csv` for CPU only. Append the checkpoint path for the optimized GPU network. The optional fourth argument is a prepared development cache with the `cache/` layout expected by [devices.py](../v4/devices.py). No cache is needed for the video timing.
