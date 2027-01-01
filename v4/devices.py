"""Hardware sensitivity on the original development inputs. Optional, requires their cache."""
import argparse
import csv
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from network import Tracker
from policy import Policy

HERE = Path(__file__).resolve().parent


def load(data):
    table = HERE / 'tables/speed.csv'
    if not table.exists():
        table = HERE / 'speed.csv'
    with table.open() as f:
        rows = [r for r in csv.DictReader(f) if int(r['round']) == 0]
    result, refs = [], {}
    for r in rows:
        if r['method'] != 'v4':
            continue
        p = data / 'cache' / r['group'] / r['match']
        array = np.load(p / (r['clip'] + '.npy'), mmap_mode='r')
        i = int(r['frame'])
        assert i == len(array)//2 and i >= 3
        x = np.empty((5, 288, 512, 3), 'f')
        x[0] = np.load(p / 'median.npy')
        x[1:] = array[i-3:i+1]
        x[1:] *= 1/64
        result.append(x)
    for tag in ('v4', 'net'):
        refs[tag] = np.array([[float(r['x']), float(r['y'])] for r in rows if r['method'] == tag])
    assert len(result) == len(refs['v4']) == len(refs['net']) == 24
    return np.stack(result), refs


def optimize(tracker):
    for block in tracker.model.modules():
        if isinstance(block, nn.Sequential) and hasattr(block, 'bn'):
            block.conv = nn.utils.fuse_conv_bn_eval(block.conv, block.bn)
            block.bn = nn.Identity()
    tracker.model.to(memory_format=torch.channels_last)
    # Include conversion in each timed call.
    tracker.model.register_forward_pre_hook(
        lambda layer, args: (args[0].contiguous(memory_format=torch.channels_last),))


def bench(xs, ref, fn, tag, size, cycles, out):
    blocks = xs.reshape((-1, size, *xs.shape[1:]))
    for x in blocks[:3]:
        fn(x)
    elapsed, ys = [], []
    for rep in range(cycles):
        for k, x in enumerate(blocks):
            start = time.perf_counter_ns()
            y = fn(x)
            ns = time.perf_counter_ns() - start
            assert y.shape == (size, 2) and np.isfinite(y).all()
            assert (y >= 0).all() and (y <= [512, 288]).all()
            elapsed.append(ns)
            ys.append(y)
            out.writerow([tag, size, rep, k, ns, *y.ravel().tolist()])
    pred = np.stack(ys).reshape(cycles, len(xs), 2)
    different = np.any(pred != ref, axis=2)
    if tag.startswith('hl'):
        assert not different.any()
    med, p95 = np.percentile(elapsed, [50, 95])/1e6
    rate = cycles*len(xs)*1e9/sum(elapsed)
    print(f'{tag:16} B{size}  ms {med:.4f} {p95:.4f}  windows/s {rate:.2f}  '
          f'changed {different.any(0).sum()}/{len(xs)}', flush=True)


def main(args):
    cv2.setNumThreads(1)
    print('torch', torch.__version__, 'CPU affinity', len(os.sched_getaffinity(0)),
          'CUDA', torch.version.cuda, 'cuDNN TF32', torch.backends.cudnn.allow_tf32, flush=True)
    xs, refs = load(args.data)
    hl = Policy(HERE/'fourth.so').predict
    assert np.array_equal(np.stack([hl(x) for x in xs]), refs['v4'])
    tags = ['cpu1', 'cpu8', 'cpu8_opt']
    if not args.cpu:
        print(torch.cuda.get_device_name())
        tags.extend(['gpu', 'gpu_amp', 'gpu_amp_opt'])
    with args.output.open('x') as f:
        out = csv.writer(f)
        out.writerow(['method', 'batch', 'pass', 'block', 'ns', 'xy_pairs...'])
        bench(xs, refs['v4'], lambda x: hl(x[0])[None], 'hl_cpu1', 1, 3, out)
        with ThreadPoolExecutor(8) as threads:
            bench(xs, refs['v4'], lambda x: np.stack(list(threads.map(hl, x))),
                  'hl_cpu8', 8, 5, out)
        for tag in tags:
            gpu = tag.startswith('gpu')
            tracker = Tracker(args.data/'balltrack_best.pth', 'cuda' if gpu else 'cpu')
            torch.set_num_threads(8 if 'cpu8' in tag else 1)
            if 'opt' in tag:
                optimize(tracker)
            def predict(x):
                if 'amp' in tag:
                    with torch.autocast('cuda', dtype=torch.float16):
                        return tracker.predict(x)
                return tracker.predict(x)
            bench(xs, refs['net'], predict, tag, 1, 1 if tag == 'cpu1' else 3, out)
            if tag != 'cpu1':
                bench(xs, refs['net'], predict, tag, 8, 5, out)
            f.flush()
            del tracker


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    parser = argparse.ArgumentParser()
    parser.add_argument('data', type=Path, help='RacketVision dev cache root with checkpoint')
    parser.add_argument('output', type=Path, help='new CSV file')
    parser.add_argument('--cpu', action='store_true')
    main(parser.parse_args())
