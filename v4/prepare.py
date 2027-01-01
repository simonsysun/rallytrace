"""Reproduce RacketVision's JPEG round trip, offline background and float resize."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryFile

import cv2
import numpy as np

from fetch import clips

SIZE = 512, 288
SOURCE = 1920, 1080


def support(n, out):
    # Only these rows/columns contribute to bilinear interpolation.
    lo = np.floor((np.arange(out) + .5) * n / out - .5).astype(int)
    return np.unique(np.r_[lo, lo + 1])


def prepare(job):
    root, sport, match, rallies = job
    folder = root / "cache" / sport / match
    folder.mkdir(exist_ok=True, parents=True)
    ready = folder / "median.npy"
    if ready.exists():
        return sport, match, "cached"
    cv2.setNumThreads(1)
    cols, rows = (support(n, out) for n, out in zip(SOURCE, SIZE))
    mx, my = np.meshgrid(cols.astype('float32'), rows.astype('float32'))
    tile = cv2.convertMaps(mx, my, cv2.CV_16SC2, nninterpolation=True)
    n = 0
    with TemporaryFile(dir=folder) as tmp:
        for r in rallies:
            path = root / sport / "videos" / f"{match}_{r}.mp4"
            cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not cap.isOpened() or count <= 0:
                raise ValueError(path)
            small = np.lib.format.open_memmap(folder / f"{r}.npy", 'w+', np.uint16,
                                              (count, 288, 512, 3))
            for i in range(count):
                ok, frame = cap.read()
                if not ok or frame.shape[:2] != SOURCE[::-1]:
                    raise ValueError((path, i))
                ok, jpg = cv2.imencode(".jpg", frame)
                if not ok:
                    raise ValueError("JPEG encoding failed")
                frame = cv2.imdecode(jpg, cv2.IMREAD_COLOR)
                tmp.write(cv2.remap(frame, *tile, cv2.INTER_NEAREST).data)
                # 3.75x scale on both axes gives exact multiples of 1/64.
                small[i] = cv2.resize(frame.astype(np.float32), SIZE) * 64
            if cap.read()[0]:
                raise ValueError(f"too many frames in {path}")
            cap.release()
            del small
            n += count
        tmp.flush()
        pixels = np.memmap(tmp, mode='r', dtype=np.uint8,
                           shape=(n, len(rows) * len(cols) * 3))
        med = np.empty(pixels.shape[1], np.uint8)
        for i in range(0, len(med), 16384):
            block = np.ascontiguousarray(pixels[:, i:i + 16384].T)
            med[i:i + 16384] = np.median(block, axis=1, overwrite_input=True)
        full = np.zeros((1080, 1920, 3), np.uint8)
        full[np.ix_(rows, cols)] = med.reshape(len(rows), len(cols), 3)
        np.save(folder / "temp.npy", cv2.resize(full, SIZE))
        (folder / "temp.npy").replace(ready)
    return sport, match, n


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root', type=Path)
    ap.add_argument('split', choices=['dev', 'check', 'test'])
    ap.add_argument('--jobs', type=int, default=3)
    args = ap.parse_args()
    games = defaultdict(list)
    for s, m, r in clips(args.root, args.split):
        games[s, m].append(r)
    jobs = [(args.root, s, m, rs) for (s, m), rs in games.items()]
    with ProcessPoolExecutor(args.jobs) as pool:
        for result in pool.map(prepare, jobs):
            print(*result, flush=True)
