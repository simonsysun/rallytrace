# Methods and reproduction

[English overview](README.md) · [中文概览](README.zh-CN.md)

## Verify the counts

Run `python3 kit.py readout` from this directory with NumPy installed. No network access, data or GPU is needed. The program uses [per-match counts](tables/transfer.csv) and [individual timings](tables/speed.csv). It also recomputes the [threshold check](tables/cuts.csv), [paired CPU and CUDA call medians](tables/gpu_run.csv) and [clip medians](tables/real_timing.csv).

## What was fixed before evaluation

One program per version, all sports. Four BGR frames ending at the target, left-padded by repeating frame zero, plus the same offline median background. The model uses the final heatmap. The primary comparison uses the CPU detector and the released checkpoint with a 0.5 heatmap threshold, batches up to eight, FP32 tensors and cuDNN TF32 permitted. A hit has Euclidean distance at most four pixels in 512 × 288 coordinates. F1 in points is 200 times hits divided by the sum of predictions and annotated positives. An incorrect position counts in both terms of the denominator.

We evaluated all 80,881 planned annotations from 154 clips or recordings. Positive visibility includes labeled occlusions. In OpenTTGames a negative coordinate signifies absence. Unlabeled video tails can enter the median. Tennis annotations can follow the leading edge of a blurred ball. OpenTTGames has machine-assisted, event-centered labels at 120 fps. Only match IDs define groups. A sample of visually similar scenes found shared court layouts. Different source names do not establish footage independence.

We pooled counts within each source. We resampled matches in pairs 10,000 times with seed 404, taking the 2.5th and 97.5th percentiles of the pooled F1 differences. Small samples limit interpretation, especially with three or four matches.

| Source | V4 minus network | 95% interval | Matches won by V4 |
|---|---:|---:|---:|
| TrackNet tennis | −3.89 | [−4.91, −2.98] | 0 / 10 |
| Badminton Test | −4.91 | [−7.41, −2.74] | 0 / 3 |
| Badminton Amateur | +0.31 | [−0.49, +0.81] | 2 / 3 |
| OpenTTGames | −0.32 | [−0.48, −0.08] | 0 / 4 |

A superiority claim required a positive lower bound in each main source. Even a five-point proximity claim required every main lower bound to exceed −5. Badminton Test fails both criteria. Amateur was separate. At the secondary two-pixel radius, V4 regressed from V3 on tennis and both badminton splits. On OpenTTGames the two-pixel score was 96.74 against 96.53 for the network, with a difference interval spanning zero. See the [center-only ablation](tables/ablation.txt).

## Follow-up checks

- The Amateur threshold sweep was added after the primary result. The network was rerun at thresholds 0.1 through 0.9. At 0.5 it reproduced all 9,466 archived predictions. We chose the best four-pixel F1 on the other two matches, breaking ties by proximity to 0.5 and then the smaller threshold. The resulting network score of 91.88 is a sensitivity check. These three matches cannot confirm a new tuned system.
- Rounding HL outputs to integers changes the two-pixel Amateur ranking. A separate exact-arithmetic boundary check recovered four network hits at four pixels and 53 at two pixels without changing the match outcomes. Tables retain the original floating-point rule.
- For the [motion diagnostic](tables/motion-counts.csv), bins 0–5 split consecutive visible displacement at 1, 3, 8, 16 and 32 pixels per frame. Bins 6 and 7 use triples of visible annotations with both displacements at least three pixels. The change in image-plane direction is below 60° in bin 6 and at least 60° in bin 7. Occlusion code 3 is excluded. These subsets describe errors and cannot identify physical impacts.
- [Earlier checks](tables/first.csv), the [27-match follow-up](tables/appendix.csv) and the [historical test](tables/test.csv) are retrospective. The historical test keeps an out-of-bounds annotation under the original nonzero rule. These rows do not enter the 80,881 timestamps.

## Hardware

`python3 kit.py build` builds four shared libraries with g++ and checks a blank window and a moving dot. The CPU detector takes a contiguous float32 array of shape (5, 288, 512, 3) in BGR order, range 0–255. Place the background first, then frames from oldest to newest. The experimental CUDA build targets an RTX 4070 (SM 8.9). With a compatible CUDA toolkit run

```sh
bash gpu/build.sh
python3 locate.py rally.mp4 positions-gpu.csv --cuda
```

The generator checks the CPU source hash and reuses its scoring functions. Candidate suppression, ordering and all scoring run on the device. Device scratch space is retained per host thread. A CUDA error aborts this command. The GPU matched all report/abstain decisions on 6,245 development windows. Nine coordinates differed by at most 0.000031 pixels.

The original timing used 24 development windows with five repeats, interleaving v3, v4, FP32 and mixed precision. Their medians were 1.71, 2.50, 13.55 and 9.09 ms. The overview reports a separate hardware study on those same inputs. CPU and GPU HL were alternated for five repeats. The neural speed run used three repeats with batch size one, folded convolution and batch normalization, channels-last layout and mixed precision. The [hardware study](tables/devices.csv) includes batch size eight for CPU HL and the network. A batch duration measures time for all eight inputs. All single calls start on the host and return positions to the host.

For the direct MP4 experiment, each run opens the recording twice, includes decoding, resizing, the median, window assembly and all 600 predictions, and excludes initialization and file export. Three runs per method rotate the order. We used [RacketVision tennis match240, rally 000](https://huggingface.co/datasets/linfeng302/RacketVision/blob/85157ca21faa2abca96d837dd2b963738029bcc8/tennis/videos/match240_000.mp4). This path reads video directly. The development cache uses a JPEG round trip and a different median protocol. Results from the two timing setups should be kept separate.

After building both implementations, use `python3 clip_speed.py rally.mp4 balltrack_best.pth times.csv` with the dependencies below. The optional `devices.py` and `gpu_compare.py` scripts take a RacketVision development cache root and a fresh CSV path. The cache must hold `balltrack_best.pth` and the files `cache/<sport>/<match>/{median,<clip>}.npy` listed in `tables/speed.csv`. The transfer experiment below needs no development cache. To reproduce the separate latency study from scratch, use a fresh working directory for the data. The first two commands download the [original footage](https://huggingface.co/datasets/linfeng302/RacketVision/tree/85157ca21faa2abca96d837dd2b963738029bcc8) and weights. The video cache needs substantial extra space.

```sh
python3 fetch.py devdata dev
python3 fetch.py devdata model
python3 prepare.py devdata dev
python3 devices.py devdata hardware.csv
python3 gpu_compare.py devdata pair.csv
python3 clip_speed.py devdata/tennis/videos/match240_000.mp4 devdata/balltrack_best.pth video.csv
```

## Reproduce the full comparison

Use a fresh extraction for each full run. The four-frame model needs a CUDA-enabled PyTorch build for the full script. Tested versions are in `requirements.txt`. Allow roughly 120 GB for data and decoded frames. Original sources remain external. Observe the dataset terms.

1. Set the environment variable `RALLY_DATA` to an empty, writable directory. Put the following original files directly inside it.
   - [TrackNet tennis on Kaggle](https://www.kaggle.com/datasets/sofuskonglevoll/tracknet-tennis), archive renamed `tennis.zip`.
   - [Shuttlecock Trajectory Dataset](https://github.com/AnInsomniacy/tracknet-series-pytorch/releases/tag/dataset-v1.0.0), archive renamed `badminton.zip`. Only Test and Amateur clips are used.
   - [OpenTTGames](https://lab.osai.ai/), matching `game_1.mp4`, `game_1.zip` and the corresponding pairs for 2, 3 and 5. Game 4 had already been used.
   - The [RacketVision checkpoint](https://huggingface.co/linfeng302/RacketVision-Models/resolve/a3760773233a0988c9605259743fbdd87c59d3a3/checkpoints/balltrack_best.pth) as `balltrack_best.pth`.
2. Install the packages in `requirements.txt`. Run `python3 kit.py build` and `python3 kit.py prepare`. Checksums, dimensions and label IDs must agree. This creates `frames` and `movies` inside the data directory.
3. Run `python3 kit.py evaluate`. It writes all predictions before joining labels. A complete run contains 80,881 positions. It produces match counts, paired match resampling intervals and the center-only comparison. The four-frame inputs repeat the first frame at the left boundary. The offline median uses up to 99 positions including future images. The complete video pipeline is not causal.
4. Optionally run `python3 kit.py camera` to check image translation on a fixed tenth of tennis and badminton timestamps. The full unmodified comparison remains primary.

The code includes the final algorithms and deterministic evaluation, not the earlier search process. Precomputed counts are supplied for convenience. See `NOTICE` for the baseline license and [RacketVision](https://github.com/OrcustD/RacketVision) for the original implementation.

On a completed evaluation in the same directory, run `python3 challenge.py`, `python3 rounding.py` or `python3 travel.py` once to repeat the corresponding follow-up. Use a new copy to repeat a run so files from different executions stay separate.
