"""Fetch only the matches used in an experiment, at immutable revisions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import time

import requests

REV = "85157ca21faa2abca96d837dd2b963738029bcc8"
DATA = f"https://huggingface.co/datasets/linfeng302/RacketVision/resolve/{REV}/"
MODEL = "https://huggingface.co/linfeng302/RacketVision-Models/resolve/a3760773233a0988c9605259743fbdd87c59d3a3/checkpoints/"
SHA = "00d707b9db7a49561c411e4765956e79bcd7c7e20c7a0a535073440b3e972342"
SPORTS = ("tennis", "badminton", "tabletennis")


def get(path, url, digest=None):
    if path.exists() and path.stat().st_size:
        if not digest or sha256(path.read_bytes()).hexdigest() == digest:
            return
    path.parent.mkdir(exist_ok=True, parents=True)
    for delay in (1, 3, 10, 30, None):
        try:
            with requests.get(url, timeout=90) as r:
                r.raise_for_status()
                body = r.content
                if not body or (digest and sha256(body).hexdigest() != digest):
                    raise ValueError(f"empty or damaged {path}")
                tmp = path.with_suffix(".part")
                tmp.write_bytes(body)
                tmp.replace(path)
                return
        except (requests.RequestException, ValueError):
            if delay is None:
                raise
            time.sleep(delay)


def clips(root, split):
    for sport in SPORTS:
        parts = {}
        for part in ("train", "val", "test"):
            file = root / sport / "info" / f"{part}.json"
            parts[part] = [tuple(x) for x in json.loads(file.read_text())]
        for a in ("train", "val"):
            if {m for m, _ in parts[a]} & {m for m, _ in parts["test"]}:
                raise ValueError(f"{sport} test matches overlap {a}")
        # Development and check each hold out whole source matches.
        train = sorted({m for m, _ in parts["train"]},
                       key=lambda m: sha256((sport + m).encode()).digest())
        width = 2 if sport == "tabletennis" else 18
        if split == "test":
            rows = parts["test"]
        else:
            start = 0 if split == "dev" else width
            matches = set(train[start:start + width])
            rows = [x for s in ("train", "val") for x in parts[s] if x[0] in matches]
        if len(set(rows)) != len(rows):
            raise ValueError("repeated clip")
        for match, rally in sorted(rows):
            yield sport, match, rally


def fetch(root, split, workers):
    def download(rel):
        get(root / rel, DATA + rel)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(download, [f"{s}/info/{p}.json" for s in SPORTS
                                 for p in ("train", "val", "test")]))
        wanted = list(clips(root, split))
        for kind in ("csv", "video"):
            paths = [f"{s}/videos/{m}_{r}.mp4" if kind == "video"
                     else f"{s}/all/{m}/csv/{r}_ball.csv" for s, m, r in wanted]
            # Interleave sports so a small, balanced pilot is ready first.
            paths.sort(key=lambda p: sha256(p.encode()).digest())
            for i, _ in enumerate(pool.map(download, paths), 1):
                if i % 10 == 0 or i == len(paths):
                    print(f"{kind} {i}/{len(paths)}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("split", choices=["dev", "check", "test", "model"])
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.split == "model":
        get(args.root / "balltrack_best.pth", MODEL + "balltrack_best.pth", SHA)
    else:
        fetch(args.root, args.split, args.workers)
