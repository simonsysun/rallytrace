# RallyTrace

[English](README.md) · [C++ 检测器](v5/fifth.cpp) · [实验方法](v5/METHODS.md) · [逐场计数](v5/counts.csv)

**491 行 C++ 能跟上突然转向的羽毛球吗？** 在 23 场职业比赛的 988 个急转标注帧中，RallyTrace 命中 **501 帧**，上一版命中 387 帧。[MS-TrackNetV3](https://github.com/OrcustD/RacketVision) 在较灵敏的阈值下命中 645 帧。

![急转命中率与整体 F1。第五版为 50.71% 和 86.34，网络阈值 0.2 时为 65.28% 和 88.45。](v5/comparison.png)

## 核心规则

回球可能沿来球方向折返。原轨迹不再可靠时，程序会从上一位置寻找朝新方向延伸的亮痕，比较沿亮痕和垂直于亮痕两个方向的亮度。

```cpp
// 简化自 departure() 和 locate()
backup_score = score + gate * max(0.f, 3 + shape);
float margin = best + min(5.f, best - next);
if (margin > risk) return original;
if (gained && alt + min(5.f, alt - runner) > 0) return backup;
return no_detection;
```

[`gate`](v5/fifth.cpp#L383-L417) 衡量来球是否平稳、出球是否突然转向。`shape` 衡量亮痕特征。[`risk`](v5/fifth.cpp#L466-L490) 在周围干扰较多时提高报点门槛。得分最高的候补点必须拿到正的加分，并通过自己的置信度检查。只调旧版门槛，让两版报点次数相同，旧版仅命中 **372** 个急转帧。

我们用[启发式学习](https://trinkle23897.github.io/learning-beyond-gradients/)回放错误、修改程序。部分常数用标注样本拟合过。推理使用单线程 CPU，无需模型权重。

## 试一段录像

在 Linux 上准备 g++、Python 3.12 和一段 16∶9 录像。请使用新的 CSV 文件名。

```sh
python3 -m pip install numpy opencv-python-headless
python3 v5/track.py build
python3 v5/track.py video rally.mp4 positions.csv
python3 v5/summary5.py
```

每行输出帧号和 512 × 288 画面上的位置。`(0, 0)` 表示没有报点。两种方法共用相同的四帧和一张**离线**中位背景图，背景可能包含未来画面。

## 取舍

全部 69,092 条标注中，第五版在无球帧少误报 382 次，整体正确定位也少了 165 次。四像素 F1 从 86.03 升至 **86.34**。网络在 0.5 和 0.2 阈值下分别为 **88.23** 和 **88.45**。本次程序开发没有使用这批录像调参，部分比赛可能与网络训练素材重合。

同一段 600 帧网球录像，单线程 CPU 程序用时 **7.06 秒**，RTX 4070 上的优化版网络用时 **10.36 秒**，均含解码。[速度测试](v5/METHODS.md#time-on-one-desktop)使用混合精度网络，与精度评估分开进行。

[复现对照实验](v5/METHODS.md) · [上一轮三项球赛评测](v4/README.zh-CN.md) · [网络代码许可](v4/NOTICE)
