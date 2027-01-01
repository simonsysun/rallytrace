"""Paired, warmed one-window CPU and CUDA calls including synchronous host I/O."""
import csv
import sys
import time
from pathlib import Path

import numpy as np
from devices import load
from policy import Policy

base = Path(__file__).resolve().parent
arm = [Policy(base/'fourth.so').predict, Policy(base/'gpu/gpu.so').predict]
xs, references = load(Path(sys.argv[1]))
for call in arm:
    for v in (np.full((5, 288, 512, 3), 60, 'f'),):
        assert not call(v).any()
        for t in range(1, 5):
            v[t, 136:139, 135+10*t:138+10*t] = 245
        assert np.linalg.norm(call(v)-[176, 137]) <= 4
    assert np.array_equal([call(x) for x in xs], references['v4'])

times = [[], []]
with open(sys.argv[2], 'x') as f:
    w = csv.writer(f)
    w.writerow(['pass', 'index', 'device', 'ns', 'x', 'y'])
    for rep in range(5):
        for i, x in enumerate(xs):
            for j in range(2):
                k = (rep+i+j) % 2
                start = time.perf_counter_ns()
                p = arm[k](x)
                ns = time.perf_counter_ns() - start
                assert np.array_equal(p, references['v4'][i])
                w.writerow([rep, i, ['cpu', 'gpu'][k], ns, *map(float, p)])
                times[k].append(ns)
for tag, t in zip(['cpu', 'gpu'], times):
    print(tag, 'n', len(t), 'median and p95 ms', np.percentile(t, [50, 95])/1e6)
