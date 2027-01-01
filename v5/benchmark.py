"""Rebuild the Professional comparison from original files. Run in a new directory."""
import argparse
import csv
import ctypes
import hashlib
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from track import HERE, V4, Policy, build, compile_cpp, detector
from protocol5 import classes, masks, specs, tally, tests
from summary5 import arms, fields, metric, read
from catalog import B, inspect
from compare4 import batches, inventory, overlap
from network import Tracker, _center
from score4 import truth


def prepare():
    import cache4
    with (B / 'badminton.zip').open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    assert 'badminton ' + digest + ' ' in (V4 / 'sources.sha').read_text()
    cache4.start = time.monotonic()
    for s in specs():
        assert list(inspect(s[:6])) == s
        cache4.cache(s)


def diagnostics(out):
    # Only the final decision changes. The diagnostic library exposes four arms.
    text = (HERE / 'fifth.cpp').read_text()
    body, sep, _ = text.rpartition('    if(margin<=risk)')
    assert sep
    temp = out / 'diagnostics.cpp'
    temp.write_text(body + (HERE / 'diagnostics.inc').read_text())
    compile_cpp(temp)
    locate = ctypes.CDLL(str(temp.with_suffix('.so').resolve())).locate
    locate.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int)
    locate.restype = None
    old, new = Policy(V4 / 'fourth.so').predict, detector()

    def trace(x):
        result = np.zeros(12, 'f')
        locate(x.ctypes.data, result.ctypes.data, 1)
        assert np.array_equal(result[:2], old(x))
        assert np.array_equal(result[2:4], new(x))
        return result
    return trace


@torch.inference_mode()
def network(tracker, x):
    frames = torch.from_numpy(x).to(tracker.device, torch.float32)
    u = frames.permute(0, 1, 4, 2, 3).flatten(1, 2) / tracker.scale
    a = tracker.model(u)[:, -1]
    assert torch.isfinite(a).all().item()
    p = a.sigmoid()
    return np.stack([np.array([_center(k) for k in (p > cut).byte().cpu().numpy()])
                     for cut in (.5, .2)], axis=1)


def predict(out):
    trace = diagnostics(out)
    tracker = Tracker(B / 'balltrack_best.pth', 'cuda')
    with ThreadPoolExecutor(6) as pool:
        for j, s in enumerate(specs()):
            ids, hl, nn = [], [], []
            for ii, x in overlap(batches(s)):
                ids.extend(ii)
                pending = list(pool.submit(trace, frame) for frame in x)
                nn.extend(network(tracker, x))
                hl.extend(p.result() for p in pending)
            assert np.array_equal(ids, np.arange(s[5]))
            np.savez(out / f'{j}.npz', hl=hl, nn=nn)
            print('Predicted', j + 1, 'of 146', flush=True)


def read_arms(out):
    hl, nn = [], []
    for j, s in enumerate(specs()):
        with np.load(out / f'{j}.npz') as data:
            assert data['hl'].shape == (s[5], 12) and data['nn'].shape == (s[5], 2, 2)
            hl.extend(data['hl'])
            nn.extend(data['nn'])
    raw, net = np.stack(hl), np.stack(nn)
    base, full, clutter, departure, incumbent = raw[:, :10].reshape(-1, 5, 2).transpose(1, 0, 2)
    margin = raw[:, 10]
    assert np.array_equal(incumbent * (margin > 0)[:, None], base)
    n = full.any(1).sum()
    take = np.argsort(-margin, kind='stable')[:n]
    matched = np.zeros_like(incumbent)
    matched[take] = incumbent[take]
    assert n == matched.any(1).sum()
    fixed = incumbent * (margin > .25)[:, None]
    return np.stack([base, full, clutter, departure, fixed, matched, net[:, 0], net[:, 1]], axis=1)


def transitions(y, p):
    """Rows are v4 decisions, columns are v5. Also check shared coordinates."""
    old, new = p[:, 0], p[:, 1]
    shared = old.any(1) & new.any(1)
    assert np.array_equal(old[shared], new[shared])
    turn, _ = masks(y[:, 1:], y[:, 0])
    a = classes(y[:, 1:], old).astype(int)
    b = classes(y[:, 1:], new).astype(int)
    return np.stack([a.T @ b, a[turn].T @ b[turn]])


def score(out):
    data = defaultdict(lambda: np.zeros((len(arms), len(fields)), int))
    points = read_arms(out)
    changes = np.zeros((2, 5, 5), int)
    offset = 0
    for s in specs():
        labels = truth(s)
        assert list(labels) == list(range(s[5]))
        y = np.array(list(labels.values()))
        p = points[offset:offset+s[5]]
        changes += transitions(y, p)
        data[s[1]] += np.array([tally(y[:, 1:], a, y[:, 0]) for a in p.transpose(1, 0, 2)])
        offset += s[5]
    assert offset == len(points) == 69092
    print('Rows v4, columns v5. Order: hit, misplaced, empty call, missed, silent.')
    print('All frames and sharp turns', changes, sep='\n')
    table = out / 'counts.csv'
    with table.open('x') as dest:
        row = csv.writer(dest).writerow
        row(['match', 'arm', *fields])
        for i in range(1, 24):
            key = 'match' + str(i)
            for arm, counts in zip(arms, data[key], strict=True):
                row([key, arm, *counts])
    read(table)


def replay(out):
    # Requires archived v4 input preparation. Only the two overall F1 scores count.
    old, new = Policy(V4 / 'fourth.so').predict, detector()
    counts = defaultdict(lambda: np.zeros((2, len(fields)), int))
    with ThreadPoolExecutor(6) as pool:
        for s in inventory():
            rows, ids = [], []
            for ii, x in overlap(batches(s)):
                ids.extend(ii)
                rows.extend(pool.map(lambda a: (old(a), new(a)), x))
            labels = truth(s)
            assert np.array_equal(ids, list(labels))
            y = np.array(list(labels.values()))
            for index, p in enumerate(np.asarray(rows).transpose(1, 0, 2)):
                counts[s[0]][index] += tally(y[:, 1:], p, y[:, 0])
    with (out / 'replay.csv').open('x') as dest:
        row = csv.writer(dest).writerow
        row(['source', 'arm', *fields[:6]])
        for name, group in counts.items():
            print(name, metric(group)[:, :2])
            for arm, c in zip(('v4', 'v5'), group):
                row([name, arm, *c[:6]])


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'predict', 'score', 'replay'])
    parser.add_argument('--output', type=Path, default=Path('results'))
    args = parser.parse_args()
    tests()
    if args.action == 'prepare':
        prepare()
    elif args.action == 'score':
        score(args.output)
    else:
        build()
        compile_cpp(V4 / 'fourth.cpp')
        args.output.mkdir(exist_ok=False)
        (predict if args.action == 'predict' else replay)(args.output)
