"""Stream a layer sample to the CUDA layout and compression benchmark."""
import json
import os
import sys
from pathlib import Path

import numpy as np


def tensor(file, suffix, shape, dtype):
    path = Path(os.environ["MODEL"]) / (file + "-00.safetensors")
    with path.open("rb") as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        meta, = [v for k, v in header.items() if k.endswith(suffix)]
        if meta["shape"] != list(shape) or meta["dtype"] != dtype:
            raise ValueError(meta)
        return np.memmap(path, dtype="<u2" if dtype == "BF16" else "<i4",
                         mode="r", shape=shape, offset=f.tell() + meta["data_offsets"][0])


def main():
    qkv = tensor("layer", "in_proj_qkv.weight", (8192, 2048), "BF16")
    gu = tensor("experts", "gate_up_proj.weight_packed", (256, 1024, 256), "I32")
    dn = tensor("experts", "down_proj.weight_packed", (256, 2048, 64), "I32")
    sys.stdout.buffer.write(qkv)
    for e in range(16):
        for g in range(4):
            for k in (0, 512):
                sys.stdout.buffer.write(gu[e, k + 128*g:k + 128*(g+1)])
    for e in range(16):
        for g in range(4):
            sys.stdout.buffer.write(dn[e, :, 16*g:16*(g+1)].copy())


if __name__ == "__main__":
    if sys.stdout.isatty():
        raise SystemExit("Pipe output directly to the model benchmark")
    main()
