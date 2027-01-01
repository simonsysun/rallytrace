"""Time direct video processing, batch one, into host memory. Optional CUDA comparison."""
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from devices import optimize
from locate import windows
from network import Tracker
from policy import Policy


def run(video, weights, output):
    base = Path(__file__).resolve().parent
    tracker = Tracker(weights, 'cuda')
    optimize(tracker)

    def network(x):
        with torch.autocast('cuda', dtype=torch.float16):
            return tracker.predict(x[None])[0]

    modes = [('hl_cpu', Policy(base/'fourth.so').predict),
             ('hl_gpu', Policy(base/'gpu/gpu.so').predict),
             ('net_gpu_amp_opt', network)]
    for _, call in modes:
        sample = np.full((5, 288, 512, 3), 60, np.float32)
        for i in range(6):
            assert np.isfinite(call(sample)).all()

    results = {}
    with output.open('x') as f:
        out = csv.writer(f)
        out.writerow(['round', 'method', 'frames', 'ns'])
        for r in range(3):
            for tag, call in modes[r:] + modes[:r]:
                start = time.perf_counter_ns()
                pred = np.stack([call(x) for _, x in windows(video)])
                ns = time.perf_counter_ns() - start
                assert len(pred) and np.isfinite(pred).all()
                assert pred.shape == (len(pred), 2)
                assert (pred >= 0).all() and (pred <= [512,288]).all()
                assert np.array_equal(pred, results.setdefault(tag, pred))
                out.writerow([r, tag, len(pred), ns])
                f.flush()
                print(r, tag, len(pred), ns/1e9, flush=True)
    a,b = results['hl_cpu'], results['hl_gpu']
    print('changed decisions', sum(a.any(1) != b.any(1)), 'max distance', np.linalg.norm(a-b, axis=1).max())
    for tag in results:
        print(tag, 'called', results[tag].any(1).sum())
    return results


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    movie, checkpoint, destination = map(Path, sys.argv[1:])
    run(movie, checkpoint, destination)
