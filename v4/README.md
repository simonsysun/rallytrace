# RallyTrace 4

[简体中文](README.zh-CN.md) · [Detector](fourth.cpp) · [Methods and data](METHODS.md) · [Match counts](tables/transfer.csv)

**How far can 439 lines of C++ get in three racket sports?** On our desktop, one CPU thread processed a 600-frame tennis clip in **7.15 seconds**. Our fastest measured neural configuration took **10.44 seconds** on an RTX 4070. The network located the ball more accurately on the three main benchmarks.

## Try your own clip on CPU

Use Linux, g++, Python 3.12 and a local 16:9 MP4 with a known frame count. Run these commands in the directory containing this file. Choose a new output filename.

```sh
python3 -m pip install numpy opencv-python-headless
python3 kit.py build
python3 locate.py rally.mp4 positions.csv
```

The CSV gives a zero-based frame number and a position on a 512 × 288 image. A point of `(0, 0)` means the program abstained. This is offline localization. The first pass samples up to 99 frames across the video for a median background, including later frames. The second pass uses four consecutive frames ending at the requested frame. Neither weights nor a GPU are required for this command.

## What the program sees

A shirt logo can move through the frame like a ball. [The detector](fourth.cpp) tests whether nearby fabric could explain that bright spot after a small shift. It checks the direction of a motion streak against earlier positions, then estimates its center from connected pixels. The same detector handles all three sports. It gets no sport label, clip ID or previous prediction.

We used heuristic learning to revise this program from errors and replays. Development used 6,245 labeled windows, including linear fits for scoring constants. The line count covers the CPU detector, including comments. The wrapper, preprocessing, optional CUDA port and evaluator are separate.

## Accuracy on 80,881 timestamps

Both methods saw identical inputs. A hit falls within four pixels of the annotation. A misplaced prediction counts as both a miss and a false alarm. Higher F1 is better. The network here is the released [MS-TrackNetV3](https://github.com/OrcustD/RacketVision), with FP32 inputs and its default 0.5 threshold.

| Source | Match IDs | Labels | HL v3 | HL v4 | Network |
|---|---:|---:|---:|---:|---:|
| TrackNet tennis | 10 | 19,835 | 89.43 | 90.00 | 93.90 |
| Badminton Test | 3 | 12,656 | 84.47 | 84.97 | 89.89 |
| Badminton Amateur | 3 | 9,466 | 90.56 | 91.17 | 90.86 |
| OpenTTGames | 4 | 38,924 | 96.93 | 97.18 | 97.50 |

V4 improved over v3 in all 20 match IDs. It beat the default network in just two, both in Amateur. That small lead was fragile. In a follow-up, we picked the network threshold for each Amateur match using only the other two. All three picked 0.2 and the pooled network score reached **91.88**. These 20 match groups are new to this evaluation. Earlier rounds used other OpenTTGames recordings. Overlap with the network's training footage remains uncertain.

The largest local weakness was sudden turns. On 221 visible, sharp direction changes in Badminton Test, v4 hit 42% and the network hit 70%. These are conditional hit rates. The [methods](METHODS.md) explain the selection and limitations.

## Where a GPU helps

| Implementation | One prediction | 600-frame MP4 |
|---|---:|---:|
| HL v4 · Ryzen 7 9700X, one thread | 2.26 ms | 7.15 s |
| HL v4 · RTX 4070, experimental | 1.78 ms | 6.59 s |
| MS-TrackNetV3 · RTX 4070, optimized mixed precision | 7.99 ms | 10.44 s |

These medians come from separate speed checks. Single calls use the same 24 prepared windows and include transfers. The video column includes decoding and preprocessing for one development clip, with three runs per method. Neither column measures live streaming. The optimized GPU paths were evaluated for speed only. Accuracy above uses CPU HL and the original network implementation.

Run `python3 kit.py readout` to check the tables with NumPy. See [reproduction instructions](METHODS.md) for the full benchmark and optional CUDA build. No footage or model weights are bundled.
