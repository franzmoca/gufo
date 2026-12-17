#!/usr/bin/env python3
"""Make a copy of a DS41 GGUF whose dense Q8_0 layer weights are Q6_K.

Decode reads every dense weight each round, so fewer bytes make it faster.
This is lossy; docs/internal/models/deepseek-v4.1-flash/EXPERIMENTS.md has
its speed and quality.

  requantize_dense.py MODEL-00001-of-N.gguf OUT_DIR --libggml libggml-base.so

OUT_DIR must be on the model's file system, and that must support reflinks
(XFS, btrfs): shards are cloned, so only the rewritten weights take space, and
shards without any are linked. A rewritten tensor keeps its offset and leaves
the end of its old space unused. The expert-tails file, which holds experts
only, is linked too. The source is never written.
"""
import argparse
import ctypes
import math
import os
import re
import struct
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

Q8_0, Q6_K = 8, 14
Q8_0_BLOCK, Q6_K_BLOCK = (32, 34), (256, 210)  # (weights, bytes)
SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def tensors(path: Path):
    """Each tensor's name, dimensions, type, offset in the file and the offset of its type field."""
    with open(path, "rb") as file:
        def scalar(code):
            return struct.unpack("<" + code, file.read(struct.calcsize("<" + code)))[0]

        def string():
            return file.read(scalar("Q")).decode("utf-8", "replace")

        def value(kind):
            if kind == 8:
                return string()
            if kind == 9:
                item, count = scalar("I"), scalar("Q")
                return [value(item) for _ in range(count)]
            return scalar(SCALARS[kind])

        if file.read(4) != b"GGUF":
            raise SystemExit(f"{path} is not a GGUF file")
        scalar("I")
        n_tensors, n_metadata = scalar("Q"), scalar("Q")
        metadata = {}
        for _ in range(n_metadata):
            key = string()
            metadata[key] = value(scalar("I"))
        found = []
        for _ in range(n_tensors):
            name = string()
            dims = [scalar("Q") for _ in range(scalar("I"))]
            type_at = file.tell()
            found.append((name, dims, scalar("I"), scalar("Q"), type_at))
        align = metadata.get("general.alignment", 32)
        data = (file.tell() + align - 1) // align * align
    return [(name, dims, kind, data + offset, at) for name, dims, kind, offset, at in found]


def requantize(ggml, pool, raw: bytes, width: int) -> np.ndarray:
    source = np.frombuffer(raw, np.uint8)
    row_in = width // Q8_0_BLOCK[0] * Q8_0_BLOCK[1]
    row_out = width // Q6_K_BLOCK[0] * Q6_K_BLOCK[1]
    rows = source.size // row_in
    out = np.empty(rows * row_out, np.uint8)

    def part(first):
        count = min(step, rows - first)
        values = np.empty(count * width, np.float32)
        ggml.dequantize_row_q8_0(source.ctypes.data + first * row_in, values.ctypes.data, values.size)
        ggml.ggml_quantize_chunk(Q6_K, values.ctypes.data, out.ctypes.data + first * row_out, 0, count, width, None)

    step = max(1, rows // 64)
    list(pool.map(part, range(0, rows, step)))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path, help="first shard, ending -00001-of-N.gguf")
    parser.add_argument("out", type=Path, help="new directory")
    parser.add_argument("--libggml", required=True, help="llama.cpp's libggml-base shared library")
    args = parser.parse_args()
    match = re.fullmatch(r"(.*)-00001-of-(\d{5})\.gguf", args.model.name)
    if not match:
        raise SystemExit("expected the first GGUF shard, ending -00001-of-NNNNN.gguf")
    shards = [args.model.with_name(f"{match[1]}-{i:05d}-of-{match[2]}.gguf") for i in range(1, int(match[2]) + 1)]

    ggml = ctypes.CDLL(args.libggml)
    pointer, size = ctypes.c_void_p, ctypes.c_int64
    ggml.dequantize_row_q8_0.argtypes = [pointer, pointer, size]
    ggml.ggml_quantize_chunk.argtypes = [ctypes.c_int, pointer, pointer, size, size, size, pointer]
    ggml.ggml_quantize_chunk.restype = ctypes.c_size_t
    ggml.ggml_quantize_init(Q6_K)

    args.out.mkdir(parents=True)
    before = after = 0
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        for shard in shards:
            # The token embedding is only looked up: it costs decode nothing.
            dense = [t for t in tensors(shard) if t[2] == Q8_0 and t[0].startswith("blk.")]
            target = args.out / shard.name
            if not dense:
                target.symlink_to(shard.resolve())
                continue
            subprocess.run(["cp", "--reflink=always", shard.resolve(), target], check=True)
            with open(shard, "rb") as source, open(target, "r+b") as out:
                for name, dims, _, offset, type_at in dense:
                    if dims[0] % Q6_K_BLOCK[0]:
                        raise SystemExit(f"{name}: {dims[0]} weights per row do not fill Q6_K blocks")
                    n_bytes = math.prod(dims) // Q8_0_BLOCK[0] * Q8_0_BLOCK[1]
                    source.seek(offset)
                    data = requantize(ggml, pool, source.read(n_bytes), dims[0])
                    out.seek(offset)
                    out.write(data)
                    out.seek(type_at)
                    out.write(struct.pack("<I", Q6_K))
                    before += n_bytes
                    after += data.size
            print(f"{shard.name}: {len(dense)} tensors", flush=True)
    tails = args.model.with_name(args.model.name + ".expert-tails")
    if tails.exists():
        (args.out / tails.name).symlink_to(tails.resolve())
    print(f"dense Q8_0 {before / 2**30:.2f} GiB -> Q6_K {after / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
