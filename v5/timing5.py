"""Warm batch-one latency and complete video time on CPU with optional CUDA NN."""
import csv
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V4 = HERE.parent / ('v4' if (HERE.parent / 'v4').is_dir() else 'round4')
sys.path.insert(0, str(V4))
from locate import windows
from policy import Policy


def methods(weights):
    calls = [('v4', Policy(V4 / 'fourth.so').predict), ('v5', Policy(HERE / 'fifth.so').predict)]
    if weights:
        import torch
        from devices import optimize
        from network import Tracker

        tracker = Tracker(weights, 'cuda')
        optimize(tracker)

        def network(x):
            with torch.autocast('cuda', dtype=torch.float16):
                return tracker.predict(x[None])[0]
        calls.append(('net_amp_opt', network))
    return calls


def check(y, n):
    assert y.shape == (n, 2) and np.isfinite(y).all()
    assert (y >= 0).all() and (y <= [512, 288]).all()


def main(video, output, weights=None, cache=None):
    calls = methods(weights)
    for tag, call in calls:
        for _ in range(6):
            check(call(np.full((5, 288, 512, 3), 60, np.float32))[None], 1)
    reference = {}
    with output.open('x') as f:
        row = csv.writer(f).writerow
        row(['unit', 'round', 'method', 'index', 'frames', 'ns'])
        if cache:
            from devices import load
            xs, refs = load(cache)
            for k in range(5):
                for i, x in enumerate(xs):
                    j = (i + k) % len(calls)
                    for tag, call in calls[j:] + calls[:j]:
                        start = time.perf_counter_ns()
                        y = call(x)
                        ns = time.perf_counter_ns() - start
                        check(y[None], 1)
                        if tag == 'v4':
                            assert np.array_equal(y, refs[tag][i].astype('f'))
                        assert np.array_equal(y, reference.setdefault((tag, i), y))
                        row(['window', k, tag, i, 1, ns])
        for k in range(3):
            j = k % len(calls)
            for tag, call in calls[j:] + calls[:j]:
                start = time.perf_counter_ns()
                pred = np.stack([call(x) for _, x in windows(video)])
                ns = time.perf_counter_ns() - start
                check(pred, len(pred))
                assert np.array_equal(pred, reference.setdefault(tag, pred))
                row(['video', k, tag, 0, len(pred), ns])
                f.flush()
                print(k, tag, len(pred), ns / 1e9, flush=True)
    with output.open() as f:
        data = list(csv.DictReader(f))
    for unit in ('window', 'video'):
        for tag, _ in calls:
            ns = [int(r['ns']) for r in data if r['unit'] == unit and r['method'] == tag]
            if ns:
                print(unit, tag, 'n, ns p0/50/95/100', len(ns), np.percentile(ns, [0, 50, 95, 100]))


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    main(*map(Path, sys.argv[1:]))
