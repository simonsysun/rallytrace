# RallyTrace

[简体中文](README.zh-CN.md) · [C++ detector](v5/fifth.cpp) · [Methods](v5/METHODS.md) · [Match counts](v5/counts.csv)

**Can 491 lines of C++ track a shuttlecock after a sharp turn?** On 23 professional badminton matches, RallyTrace found the shuttle in **501 of 988** sharp-turn frames, up from 387. [MS-TrackNetV3](https://github.com/OrcustD/RacketVision) found it in 645 at its more sensitive setting.

![Sharp-turn hit rate and overall F1. RallyTrace v5 scored 50.71% and 86.34. MS-TrackNetV3 at 0.2 scored 65.28% and 88.45.](v5/comparison.png)

## The heuristic

A return can send the shuttle back along its incoming path. When the original track loses confidence, look for a fresh streak of light pointing away from the last position. Compare its brightness along and across the new direction.

```cpp
// Simplified from departure() and locate().
backup_score = score + gate * max(0.f, 3 + shape);
float margin = best + min(5.f, best - next);
if (margin > risk) return original;
if (gained && alt + min(5.f, alt - runner) > 0) return backup;
return no_detection;
```

[`gate`](v5/fifth.cpp#L383-L417) rewards a stable approach followed by a bend. `shape` measures the streak. [`risk`](v5/fifth.cpp#L466-L490) raises the bar in clutter. The best backup must receive a positive bonus and clear its own margin check. Matching v5’s prediction count by adjusting only the old threshold gave **372** turn hits.

We used [heuristic learning](https://trinkle23897.github.io/learning-beyond-gradients/) to revise the program from replayed errors. Some constants were fitted on labeled examples. Inference runs on one CPU thread without model weights.

## Try it

On Linux with g++, Python 3.12 and a 16:9 video, choose a new CSV filename.

```sh
python3 -m pip install numpy opencv-python-headless
python3 v5/track.py build
python3 v5/track.py video rally.mp4 positions.csv
python3 v5/summary5.py
```

Output is a frame index and a position at 512 × 288 resolution. `(0, 0)` means no detection. Both methods see the same four frames and an **offline** median background that can include future frames.

## The trade-off

Across 69,092 labels, v5 made 382 fewer false calls on empty frames but lost 165 correct detections overall. F1 within four pixels rose from 86.03 to **86.34**. The neural network scored **88.23** at threshold 0.5 and **88.45** at 0.2. The footage was new to this revision and may overlap network training broadcasts.

On one 600-frame tennis clip, the CPU detector took **7.06 s** and the optimized network on an RTX 4070 took **10.36 s**. Both include decoding. The [speed test](v5/METHODS.md#time-on-one-desktop) used mixed precision for the network, separately from accuracy evaluation.

[Reproduce the comparison](v5/METHODS.md) · [Previous three-sport evaluation](v4/README.md) · [Network license](v4/NOTICE)
