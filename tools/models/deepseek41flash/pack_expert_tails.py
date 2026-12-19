#!/usr/bin/env python3
"""Pack the tail of every routed expert of a DS41 GGUF into one file for a second drive.

With --stream-experts, a missing expert's gate, up and down projections are
read from the model's drive. When MODEL.gguf.expert-tails exists (the file
itself or a symlink to it on another NVMe drive), each projection's read is
split: the head comes from the GGUF and the tail from this file at the same
time, so the two drives' bandwidths add. The bytes are copied unchanged, so
results do not change.

The file keeps, for each projection, the bytes from a cut point (--head, the
smallest share of each projection read from the GGUF, rounded up to a 4 KiB
multiple) to its end. An expert's
three tails are stored next to each other, each padded to 4 KiB, so direct
I/O reads one contiguous record. On btrfs the file is created without
copy-on-write (which also disables compression), as direct I/O needs.

Layout (little endian):
  header (8 KiB): magic "GUFOETL1", u32 version, u32 layers, u32 experts,
    u32 head share in millionths, then per shard
    (u32 count, then for each: u64 size), then per layer and projection:
    u64 expert bytes, u64 cut, u64 tail bytes padded, u64 offset of the
    projection's first expert in its shard, u32 shard index;
    per layer: u64 first record offset, u64 record bytes.
  records: layer L's expert e at first_record[L] + e * record_bytes[L].
"""
from concurrent.futures import ThreadPoolExecutor
import argparse
import fcntl
import hashlib
import mmap
import os
from pathlib import Path
import random
import re
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from gufo.gguf import parse_gguf  # noqa: E402

BLOCK_BYTES = {16: 66, 17: 74, 18: 98, 19: 50, 20: 18 * 8, 21: 110, 22: 82, 23: 136, 29: 56,
               10: 84, 11: 110, 12: 144, 13: 176, 14: 210, 39: 17 * 8}
MAX_EXPERT = 384
N_LAYER = 40
ALIGN = 4096
HEADER = 8192
HEADER_V2 = 40960  # 8 KiB metadata + up to 32 KiB uint16 slot_of[layer][expert]
MAGIC = b"GUFOETL1"
VERSION = 1
VERSION_V2 = 2
FLAG_IS_HEAD = 1
FLAG_HAS_SLOT_MAP = 2
FS_IOC_GETFLAGS = 0x80086601
FS_IOC_SETFLAGS = 0x40086602
FS_NOCOW_FL = 0x00800000
PROJ = ("gate", "up", "down")


def shards(first: Path) -> list[Path]:
    match = re.fullmatch(r"(.*)-00001-of-(\d{5})\.gguf", str(first))
    if not match:
        raise SystemExit("expected the first GGUF shard, ending -00001-of-NNNNN.gguf")
    return [Path(f"{match[1]}-{i:05d}-of-{match[2]}.gguf") for i in range(1, int(match[2]) + 1)]


def expert_spans(paths: list[Path]):
    """{layer: [(shard, offset of expert 0, expert bytes)] for gate, up, down}, and the experts per layer."""
    spans, counts = {}, set()
    for index, path in enumerate(paths):
        gguf = parse_gguf(path)
        for tensor in gguf["tensors"]:
            match = re.fullmatch(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight", tensor["name"])
            if not match:
                continue
            experts, rows, cols = tensor["shape"]
            counts.add(experts)
            if not 0 < experts <= MAX_EXPERT or cols % 256 or tensor["type"] not in BLOCK_BYTES:
                raise SystemExit(f"unsupported expert tensor {tensor['name']} ({tensor['type_name']})")
            per_expert = rows * cols // 256 * BLOCK_BYTES[tensor["type"]]
            spans.setdefault(int(match[1]), [None] * 3)[PROJ.index(match[2])] = (
                index, gguf["data_offset"] + tensor["offset"], per_expert)
    if not spans or any(None in v for v in spans.values()):
        raise SystemExit("every MoE layer needs gate, up and down expert tensors")
    if len(counts) != 1:
        raise SystemExit("every expert tensor needs the same expert count")
    return spans, counts.pop()


def pad(n: int) -> int:
    return (n + ALIGN - 1) // ALIGN * ALIGN


def set_nocow(fd: int) -> bool:
    """Marks an empty file NOCOW on filesystems that support it (btrfs); False if not set."""
    try:
        flags = struct.unpack("l", fcntl.ioctl(fd, FS_IOC_GETFLAGS, struct.pack("l", 0)))[0]
        fcntl.ioctl(fd, FS_IOC_SETFLAGS, struct.pack("l", flags | FS_NOCOW_FL))
        flags = struct.unpack("l", fcntl.ioctl(fd, FS_IOC_GETFLAGS, struct.pack("l", 0)))[0]
        return bool(flags & FS_NOCOW_FL)
    except OSError:
        return False


def read_direct(fd: int, buf: mmap.mmap, offset: int, size: int) -> memoryview:
    start = offset // ALIGN * ALIGN
    length = pad(offset - start + size)
    view = memoryview(buf)[:length]
    done = 0
    while done < offset - start + size:
        got = os.preadv(fd, [view[done:]], start + done)
        if not got:
            raise OSError("short read")
        done += got
    return view[offset - start:offset - start + size]


def load_rank_slots(path: Path | None, n_layer: int, n_expert: int) -> list[list[int]]:
    """Returns slot_of[layer][expert] = on-disk index (0 = hottest), or identity.

    Accepts either an expert_rank.inc integer list or a DS41_EXPERT_HISTOGRAM_V1
    text file (matching expert_store.cpp's histogram_ranking).
    """
    if path is None:
        return [list(range(n_expert)) for _ in range(n_layer)]
    text = path.read_text()
    lines = text.splitlines()
    if lines and lines[0].strip() == "DS41_EXPERT_HISTOGRAM_V1":
        counts = [[0] * n_expert for _ in range(n_layer)]
        for lineno, line in enumerate(lines[1:], start=2):
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 3:
                raise SystemExit(f"{path}:{lineno}: invalid histogram row")
            l, e, c = int(parts[0]), int(parts[1]), int(parts[2])
            if not (0 <= l < n_layer and 0 <= e < n_expert and c > 0):
                raise SystemExit(f"{path}:{lineno}: out-of-range histogram entry")
            counts[l][e] = c
        slot_of = [[0] * n_expert for _ in range(n_layer)]
        for l in range(n_layer):
            order = sorted(range(n_expert), key=lambda e: (-counts[l][e], e))
            for s, e in enumerate(order):
                slot_of[l][e] = s
        return slot_of
    nums = [int(m) for m in re.findall(r"\b\d+\b", re.sub(r"/\*.*?\*/", "", text, flags=re.S))]
    if len(nums) != n_layer * n_expert:
        raise SystemExit(f"{path}: expected {n_layer * n_expert} rank entries, got {len(nums)}")
    order = [[] for _ in range(n_layer)]
    for idx in nums:
        order[idx // n_expert].append(idx % n_expert)
    slot_of = [[0] * n_expert for _ in range(n_layer)]
    for l in range(n_layer):
        if len(order[l]) != n_expert or set(order[l]) != set(range(n_expert)):
            raise SystemExit(f"{path}: layer {l} rank entries are not a permutation")
        for s, e in enumerate(order[l]):
            slot_of[l][e] = s
    return slot_of


def build_v2_header(
    n_layer: int,
    n_expert: int,
    start_ppm: int,
    end_ppm: int,
    is_head: bool,
    paths: list[Path],
    table: dict,
    first_record: dict,
    record_bytes: dict,
    slot_of: list[list[int]],
) -> bytes:
    header = bytearray(HEADER_V2)
    flags = (FLAG_IS_HEAD if is_head else 0) | FLAG_HAS_SLOT_MAP
    struct.pack_into(
        "<8sIIIIIII", header, 0, MAGIC, VERSION_V2, n_layer, n_expert,
        start_ppm, end_ppm, flags, len(paths),
    )
    pos = 36
    for path in paths:
        struct.pack_into("<Q", header, pos, path.stat().st_size)
        pos += 8
    for layer in range(n_layer):
        for p in range(3):
            size, start, end, padded, base, shard = table[layer, p]
            struct.pack_into("<QQQQQI", header, pos, size, start, end, padded, base, shard)
            pos += 44
    for layer in range(n_layer):
        struct.pack_into("<QQ", header, pos, first_record[layer], record_bytes[layer])
        pos += 16
    if pos > HEADER:
        raise SystemExit(f"v2 header metadata overflow: {pos} > {HEADER}")
    spos = HEADER
    for layer in range(n_layer):
        for e in range(n_expert):
            struct.pack_into("<H", header, spos, slot_of[layer][e])
            spos += 2
    if spos > HEADER_V2:
        raise SystemExit(f"v2 slot map overflow: {spos} > {HEADER_V2}")
    return bytes(header)


def write_all(fd: int, data: memoryview, offset: int) -> None:
    done = 0
    total = len(data)
    while done < total:
        n = os.pwrite(fd, data[done:], offset + done)
        if not n:
            raise OSError("short write")
        done += n


def parse_stripe_spec(spec: str) -> tuple[Path, float, float]:
    parts = spec.rsplit(":", 2)
    if len(parts) != 3:
        raise SystemExit(f"invalid --stripe '{spec}': expected PATH:START:END")
    path_str, start_str, end_str = parts
    try:
        start = float(start_str)
        end = float(end_str)
    except ValueError as exc:
        raise SystemExit(f"invalid --stripe '{spec}': {exc}") from exc
    if not (0.0 <= start < end <= 1.0):
        raise SystemExit(f"invalid --stripe '{spec}': need 0 <= START < END <= 1")
    return Path(path_str), start, end


def build_weighted_stripes(paths: list[Path], weights_str: str) -> list[tuple[Path, float, float]]:
    try:
        weights = [float(w.strip()) for w in weights_str.split(",") if w.strip()]
    except ValueError as exc:
        raise SystemExit(f"invalid --weights '{weights_str}': {exc}") from exc
    if len(weights) != len(paths) or not weights or any(w <= 0.0 for w in weights):
        raise SystemExit("--weights must supply one positive float per --stripe-out")
    total = sum(weights)
    specs = []
    acc = 0.0
    for i, (path, w) in enumerate(zip(paths, weights)):
        start = 0.0 if i == 0 else acc / total
        acc += w
        end = 1.0 if i == len(weights) - 1 else acc / total
        specs.append((path, start, end))
    return specs


def verify_stripes(
    paths: list[Path],
    spans: dict,
    n_expert: int,
    stripes: list[dict],
    slot_of: list[list[int]],
    samples: int,
    seed: int = 42,
) -> None:
    layers = sorted(spans)
    rng = random.Random(seed)
    src = [os.open(p, os.O_RDONLY) for p in paths]
    s_fds = [os.open(st["path"], os.O_RDONLY) for st in stripes]
    try:
        for i in range(samples):
            l = rng.choice(layers)
            e = rng.randrange(n_expert)
            p = rng.randrange(3)
            shard, base, size = spans[l][p]
            slot = slot_of[l][e]
            for st_idx, st in enumerate(stripes):
                _, s_start, s_end, _, _, _ = st["table"][l, p]
                poff = sum(st["table"][l, q][3] for q in range(p))
                s_len = s_end - s_start
                expected = os.pread(src[shard], s_len, base + e * size + s_start)
                actual = os.pread(s_fds[st_idx], s_len, st["first"][l] + slot * st["rec"][l] + poff)
                if expected != actual:
                    raise SystemExit(
                        f"verify failed on sample {i}: stripe {st_idx} layer {l} expert {e} proj {p} "
                        f"[{s_start}..{s_end})"
                    )
        print(f"verified {samples} random (layer, expert, proj) slices across {len(stripes)} stripe(s): 100% byte-identical")
    finally:
        for fd in src:
            os.close(fd)
        for fd in s_fds:
            os.close(fd)


def pack_stripes(
    paths: list[Path],
    spans: dict,
    n_expert: int,
    stripe_specs: list[tuple[Path, float, float]],
    rank_inc: Path | None,
    require_full_coverage: bool = True,
    verify_samples: int = 0,
    only: int | None = None,
) -> int:
    layers = sorted(spans)
    specs = sorted(stripe_specs, key=lambda x: (x[1], x[2]))
    if require_full_coverage:
        if specs[0][1] != 0.0 or specs[-1][2] != 1.0:
            raise SystemExit("stripes must start at 0.0 and end at 1.0")
        for i in range(len(specs) - 1):
            if specs[i + 1][1] > specs[i][2] + 1e-9:
                raise SystemExit(
                    f"gap between stripe {i} (end {specs[i][2]}) and stripe {i + 1} (start {specs[i + 1][1]})"
                )
    slot_of = load_rank_slots(rank_inc, len(layers), n_expert)
    expert_at = [[0] * n_expert for _ in layers]
    for l in layers:
        for e, s in enumerate(slot_of[l]):
            expert_at[l][s] = e

    stripes = []
    for idx, (out_path, start_f, end_f) in enumerate(specs):
        table, first, rec = {}, {}, {}
        off = HEADER_V2
        for l in layers:
            r = 0
            for p, (shard, base, size) in enumerate(spans[l]):
                s_start = 0 if start_f == 0.0 else -(-int(size * start_f) // ALIGN) * ALIGN
                s_end = size if end_f == 1.0 else -(-int(size * end_f) // ALIGN) * ALIGN
                if not (0 <= s_start < s_end <= size):
                    raise SystemExit(
                        f"stripe {idx} layer {l} proj {p}: invalid range [{s_start}..{s_end}) for {size}"
                    )
                sp = pad(s_end - s_start)
                table[l, p] = (size, s_start, s_end, sp, base, shard)
                r += sp
            first[l], rec[l] = off, r
            off += r * n_expert
        hdr = build_v2_header(
            len(layers), n_expert, round(start_f * 1e6), round(end_f * 1e6),
            start_f == 0.0 and end_f < 1.0, paths, table, first, rec, slot_of,
        )
        stripes.append({
            "path": out_path,
            "start_f": start_f,
            "end_f": end_f,
            "table": table,
            "first": first,
            "rec": rec,
            "total": off,
            "hdr": hdr,
        })

    if require_full_coverage:
        for l in layers:
            for p in range(3):
                size = spans[l][p][2]
                if stripes[0]["table"][l, p][1] != 0 or stripes[-1]["table"][l, p][2] != size:
                    raise SystemExit(f"layer {l} proj {p}: stripes do not span [0..{size})")
                for i in range(len(stripes) - 1):
                    if stripes[i + 1]["table"][l, p][1] > stripes[i]["table"][l, p][2]:
                        raise SystemExit(f"layer {l} proj {p}: byte gap between stripe {i} and {i + 1}")

    if only is not None:
        if not 0 <= only < len(stripes):
            raise SystemExit(f"--stripe-only {only}: the set has stripes 0..{len(stripes) - 1}")
        stripes = [stripes[only]]
    for idx, st in enumerate(stripes, only or 0):
        print(
            f"v2 stripe {idx} [{st['start_f']:.4f}..{st['end_f']:.4f}]: "
            f"{st['total'] / 2**30:.2f} GiB -> {st['path']}"
        )
    if rank_inc:
        print(f"ordering experts by rank from {rank_inc}")

    fds = []
    tmps = []
    for idx, st in enumerate(stripes):
        st["path"].parent.mkdir(parents=True, exist_ok=True)
        tmp = st["path"].with_name(st["path"].name + ".partial")
        tmp.unlink(missing_ok=True)
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        if not set_nocow(fd):
            print(f"note: stripe {idx} NOCOW not set (fine on xfs/ext4)")
        fds.append(fd)
        tmps.append(tmp)

    src = [os.open(p, os.O_RDONLY) for p in paths]
    max_proj = max(spans[l][p][2] * n_expert for l in layers for p in range(3))
    proj_buf = bytearray(max_proj)
    stripe_bufs = [bytearray(max(st["rec"][l] * n_expert for l in layers)) for st in stripes]
    try:
        for fd, st in zip(fds, stripes):
            os.ftruncate(fd, st["total"])
            write_all(fd, memoryview(st["hdr"]), 0)
        with ThreadPoolExecutor(max_workers=len(stripes)) as pool:
            for l in layers:
                views = [
                    memoryview(buf)[:st["rec"][l] * n_expert]
                    for buf, st in zip(stripe_bufs, stripes)
                ]
                for p, (shard, base, size) in enumerate(spans[l]):
                    total_p = size * n_expert
                    pv = memoryview(proj_buf)[:total_p]
                    done = 0
                    while done < total_p:
                        got = os.preadv(src[shard], [pv[done:]], base + done)
                        if not got:
                            raise OSError("short read")
                        done += got
                    for st, sv in zip(stripes, views):
                        _, s_start, s_end, _, _, _ = st["table"][l, p]
                        poff = sum(st["table"][l, q][3] for q in range(p))
                        s_len = s_end - s_start
                        rec = st["rec"][l]
                        for s in range(n_expert):
                            e = expert_at[l][s]
                            eb = e * size
                            dst = s * rec + poff
                            sv[dst:dst + s_len] = pv[eb + s_start:eb + s_end]
                    pv.release()
                futs = [
                    pool.submit(write_all, fd, sv, st["first"][l])
                    for fd, sv, st in zip(fds, views, stripes)
                ]
                for f in futs:
                    f.result()
                for sv in views:
                    sv.release()
                print(f"\r  packed layer {l + 1:2d}/{len(layers)}", end="", flush=True)
        for fd in fds:
            os.fsync(fd)
    finally:
        for fd in src:
            os.close(fd)
        for fd in fds:
            os.close(fd)
    for tmp, st in zip(tmps, stripes):
        os.replace(tmp, st["path"])
    print("\ndone")
    if verify_samples > 0:
        verify_stripes(paths, spans, n_expert, stripes, slot_of, verify_samples)
    return 0


def pack_v2(args, paths: list[Path], spans: dict, n_expert: int) -> int:
    head_share = args.head
    bulk_share = args.bulk_head if args.bulk_head is not None else args.head
    if not (0.0 < bulk_share <= head_share < 1.0):
        raise SystemExit("--bulk-head must satisfy 0 < bulk-head <= head < 1")
    specs: list[tuple[Path, float, float]] = []
    if args.heads_out:
        specs.append((args.heads_out, 0.0, head_share))
    specs.append((args.out, bulk_share, 1.0))
    return pack_stripes(
        paths, spans, n_expert, specs, args.rank_inc,
        require_full_coverage=args.heads_out is not None,
        verify_samples=args.verify,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="first backbone GGUF shard")
    parser.add_argument("--out", type=Path, default=None,
                        help="output file on the second drive; link it as MODEL.gguf.expert-tails")
    parser.add_argument("--heads-out", type=Path, default=None,
                        help="optional v2 packed heads file on the first drive; link as MODEL.gguf.expert-heads")
    parser.add_argument("--head", type=float, default=0.5,
                        help="smallest share of each projection read from the first drive during decode (default 0.5)")
    parser.add_argument("--bulk-head", type=float, default=None,
                        help="optional v2 head share for bulk/prefill reads (<= --head); creates an overlapping band [bulk-head..head] on both drives")
    parser.add_argument("--rank-inc", type=Path, default=None,
                        help="optional v2 expert_rank.inc file; stores each layer's experts sorted hottest-first")
    parser.add_argument("--stripe", action="append", default=None, metavar="PATH:START:END",
                        help="repeatable v2 stripe spec (fractions in [0.0, 1.0] covering [0.0, 1.0]); link as MODEL.gguf.expert-stripe.0..N-1")
    parser.add_argument("--stripe-out", action="append", type=Path, default=None,
                        help="repeatable v2 stripe output path, paired with --weights")
    parser.add_argument("--weights", type=str, default=None,
                        help="comma-separated positive drive weights for --stripe-out (e.g. 40,37,23)")
    parser.add_argument("--stripe-only", type=int, default=None, metavar="INDEX",
                        help="check the whole stripe set but write only this stripe; the others must already exist with the same ranking")
    parser.add_argument("--verify", type=int, default=0,
                        help="verify N random (layer, expert, proj) slices byte-for-byte against GGUF shards after packing")
    args = parser.parse_args()
    paths = shards(args.model)
    spans, n_expert = expert_spans(paths)
    layers = sorted(spans)
    if layers != list(range(N_LAYER)):
        raise SystemExit(f"expected expert layers 0-{N_LAYER - 1}")
    if args.stripe or args.stripe_out:
        if args.stripe and args.stripe_out:
            parser.error("use either --stripe or --stripe-out/--weights, not both")
        if args.out is not None or args.heads_out is not None:
            parser.error("cannot combine --stripe/--stripe-out with --out/--heads-out")
        if args.stripe:
            specs = [parse_stripe_spec(s) for s in args.stripe]
        else:
            if not args.weights:
                parser.error("--stripe-out requires --weights")
            specs = build_weighted_stripes(args.stripe_out, args.weights)
        return pack_stripes(
            paths, spans, n_expert, specs, args.rank_inc,
            require_full_coverage=True, verify_samples=args.verify, only=args.stripe_only,
        )
    if args.stripe_only is not None:
        parser.error("--stripe-only requires --stripe or --stripe-out")
    if args.out is None:
        parser.error("--out is required unless --stripe or --stripe-out is used")
    if not 0.0 < args.head < 1.0:
        parser.error("--head must be between 0 and 1")
    if args.heads_out is not None or args.bulk_head is not None or args.rank_inc is not None:
        return pack_v2(args, paths, spans, n_expert)

    # Per layer and projection: cut, padded tail; per layer: record bytes and offsets.
    table, first_record, record_bytes = {}, {}, {}
    offset = HEADER
    for layer in layers:
        record = 0
        for p, (shard, base, size) in enumerate(spans[layer]):
            # A page-aligned cut lets the tail's direct read land in place
            # in the expert's (page-aligned) cache slot.
            cut = -(-int(size * args.head) // ALIGN) * ALIGN
            if not 0 < cut < size:
                raise SystemExit(f"layer {layer} projection {p}: {size} bytes cannot be cut at {args.head}")
            table[layer, p] = (size, cut, pad(size - cut), base, shard)
            record += pad(size - cut)
        first_record[layer], record_bytes[layer] = offset, record
        offset += record * n_expert
    total = offset

    header = bytearray(HEADER)
    struct.pack_into("<8sIIII", header, 0, MAGIC, VERSION, N_LAYER, n_expert, round(args.head * 1e6))
    pos = 24
    struct.pack_into("<I", header, pos, len(paths))
    pos += 4
    for path in paths:
        struct.pack_into("<Q", header, pos, path.stat().st_size)
        pos += 8
    for layer in range(N_LAYER):
        for p in range(3):
            size, cut, tail, base, shard = table.get((layer, p), (0, 0, 0, 0, 0))
            struct.pack_into("<QQQQI", header, pos, size, cut, tail, base, shard)
            pos += 36
    for layer in range(N_LAYER):
        struct.pack_into("<QQ", header, pos, first_record.get(layer, 0), record_bytes.get(layer, 0))
        pos += 16
    if pos > HEADER:
        raise SystemExit("header overflow")

    print(f"{len(layers)} layers, head share {args.head:.2f}: {total / 2**30:.2f} GiB to {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.name + ".partial")
    tmp.unlink(missing_ok=True)
    out = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    if not set_nocow(out):
        print("note: could not mark the file NOCOW (fine on ext4/xfs; on btrfs direct reads would be buffered)")
    src = [os.open(p, os.O_RDONLY | os.O_DIRECT) for p in paths]
    buf = mmap.mmap(-1, 64 << 20)
    digest = hashlib.sha256()
    try:
        os.ftruncate(out, total)
        os.pwrite(out, bytes(header), 0)
        done = 0
        for layer in layers:
            for p in range(3):
                size, cut, tail, base, shard = table[layer, p]
                piece = sum(table[layer, q][2] for q in range(p))
                for e in range(n_expert):
                    data = read_direct(src[shard], buf, base + e * size + cut, size - cut)
                    os.pwrite(out, data, first_record[layer] + e * record_bytes[layer] + piece)
                    if e in (0, n_expert - 1):
                        digest.update(data)
                    data.release()
                    done += size - cut
            print(f"\r  layer {layer:2d}: {done / 2**30:6.1f} GiB", end="", flush=True)
        os.fsync(out)
    finally:
        buf.close()
        for fd in src:
            os.close(fd)
        os.close(out)
    os.replace(tmp, args.out)
    print(f"\ndone; sample digest {digest.hexdigest()[:16]}")
    link = Path(str(args.model) + ".expert-tails")
    print(f"to use it: ln -s {args.out.resolve()} {link}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
