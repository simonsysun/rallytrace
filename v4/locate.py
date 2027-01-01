"""Locate a ball in a local video. CPU by default. No model or data download."""
import argparse
import csv
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from policy import Policy


def read_video(path, sample=None):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or total <= 0:
            raise ValueError(f'Expected a video with a known frame count: {path}')
        keep = None if sample is None else set(np.linspace(0, total-1, min(total, sample), dtype=int))
        for i in range(total):
            if not cap.grab():
                raise ValueError(f'Decoding stopped before frame {i}')
            if keep is not None and i not in keep:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError(f'Cannot read frame {i}')
            yield i, frame
        if cap.grab():
            raise ValueError('More frames than the container reports')
    finally:
        cap.release()


def windows(path):
    cv2.setNumThreads(1)
    size = (512, 288)
    samples = [cv2.resize(f, size) for _, f in read_video(path, 99)]
    window = np.empty((5, 288, 512, 3), np.float32)
    window[0] = np.median(samples, axis=0).astype(np.uint8)
    recent = deque(maxlen=4)
    for i, frame in read_video(path):
        image = cv2.resize(frame.astype(np.float32), size)
        recent.append(image)
        while len(recent) < 4:
            recent.append(image)
        for j, f in enumerate(recent, 1):
            window[j] = f
        yield i, window  # Reused buffer. Consume it before requesting the next frame.


def locate(path, cuda=False):
    base = Path(__file__).resolve().parent
    policy = Policy(base / ('gpu/gpu.so' if cuda else 'fourth.so'))
    for i, window in windows(path):
        x, y = policy.predict(window)
        yield i, float(x), float(y)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('output', type=Path, help='new CSV in 512 x 288 coordinates')
    parser.add_argument('--cuda', action='store_true', help='use the experimental CUDA build')
    args = parser.parse_args()
    with args.output.open('x') as f:
        out = csv.writer(f)
        out.writerow(['frame', 'x', 'y'])
        out.writerows(locate(args.video, args.cuda))
