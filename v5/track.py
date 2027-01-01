"""Build the CPU detector or process one local video."""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V4 = HERE.parent / 'v4'
sys.path.insert(0, str(V4))
from policy import Policy


def compile_cpp(source):
    subprocess.run(['g++', '-std=c++17', '-O3', '-march=native', '-fPIC', '-shared',
                    str(source), '-o', str(source.with_suffix('.so'))], check=True)


def detector():
    return Policy(HERE / 'fifth.so').predict


def build():
    compile_cpp(HERE / 'fifth.cpp')
    predict = detector()
    x = np.full((5, 288, 512, 3), 60, np.float32)
    assert not predict(x).any()
    for t in range(1, 5):
        x[t, 136:139, 135 + 10*t:138 + 10*t] = 245
    xy = predict(x)
    assert np.linalg.norm(xy - [176, 137]) <= 4
    print('Moving dot near (176, 137) found at', xy)


def track(movie, output):
    from locate import windows
    predict = detector()
    with output.open('x') as dest:
        writer = csv.writer(dest)
        writer.writerow(['frame', 'x', 'y'])
        for i, x in windows(movie):
            writer.writerow([i, *map(float, predict(x))])


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    commands.add_parser('build')
    video = commands.add_parser('video')
    video.add_argument('input', type=Path)
    video.add_argument('output', type=Path, help='New CSV filename')
    args = parser.parse_args()
    if args.action == 'build':
        build()
    else:
        track(args.input, args.output)
