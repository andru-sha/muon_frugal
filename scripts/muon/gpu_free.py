#!/usr/bin/env python
"""Print "<torch index> <free MB> <total MB>" for every GPU visible to torch (uses torch.cuda.mem_get_info).

nvidia-smi can list GPUs that CUDA in this environment cannot use, so GPU choice goes through torch.
Indices are the ones to put into CUDA_VISIBLE_DEVICES / run_grid.py --gpus (same CUDA_DEVICE_ORDER).
  python scripts/muon/gpu_free.py            # all GPUs
  python scripts/muon/gpu_free.py --gpu 2    # one GPU
  python scripts/muon/gpu_free.py --best     # index of the GPU with the most free memory
"""
import argparse
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--gpu", type=int, default=None)
ap.add_argument("--best", action="store_true")
a = ap.parse_args()

os.environ.pop("CUDA_VISIBLE_DEVICES", None)
import torch  # noqa: E402

if not torch.cuda.is_available():
    sys.exit(1)
ids = [a.gpu] if a.gpu is not None else list(range(torch.cuda.device_count()))
rows = []
for i in ids:
    free, total = torch.cuda.mem_get_info(i)
    rows.append((i, free // 2**20, total // 2**20))
if a.best:
    print(max(rows, key=lambda r: r[1])[0], max(rows, key=lambda r: r[1])[1])
else:
    for r in rows:
        print(*r)
