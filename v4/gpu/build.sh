#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -B generate.py
nvcc --std=c++17 -O3 -arch=sm_89 --fmad=false --expt-relaxed-constexpr -Xcompiler=-fPIC -shared gpu.cu -o gpu.so
sha256sum ../fourth.cpp generate.py port.cu.in gpu.cu gpu.so
nm -D gpu.so | grep ' T locate$'
