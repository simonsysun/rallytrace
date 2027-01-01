from pathlib import Path
import os,shutil
def root():
    p=Path(os.environ['RALLY_DATA']).expanduser().resolve(strict=True)
    if not p.is_dir():raise ValueError(p)
    return p
