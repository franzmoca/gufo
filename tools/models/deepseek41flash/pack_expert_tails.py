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
    """Returns slot_of[layer][expert] = on-disk index (0 = hottest), or identity."""
    if path is None:
        return [list(range(n_expert)) for _ in range(n_layer)]
    text = path.read_text()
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


def pack_v2(args, paths: list[Path], spans: dict, n_expert: int) -> int:
    layers = sorted(spans)
    head_share = args.head
    bulk_share = args.bulk_head if args.bulk_head is not None else args.head
    if not (0.0 < bulk_share <= head_share < 1.0):
        raise SystemExit("--bulk-head must satisfy 0 < bulk-head <= head < 1")
    slot_of = load_rank_slots(args.rank_inc, len(layers), n_expert)
    expert_at = [[0] * n_expert for _ in layers]
    for l in layers:
        for e, s in enumerate(slot_of[l]):
            expert_at[l][s] = e

    head_table, head_first, head_rec = {}, {}, {}
    tail_table, tail_first, tail_rec = {}, {}, {}
    h_off = HEADER_V2
    t_off = HEADER_V2
    for l in layers:
        hr = tr = 0
        for p, (shard, base, size) in enumerate(spans[l]):
            h_end = -(-int(size * head_share) // ALIGN) * ALIGN
            t_start = -(-int(size * bulk_share) // ALIGN) * ALIGN
            if not (0 < t_start <= h_end < size):
                raise SystemExit(f"layer {l} proj {p}: invalid cuts {t_start}, {h_end} for {size}")
            hp = pad(h_end)
            tp = pad(size - t_start)
            head_table[l, p] = (size, 0, h_end, hp, base, shard)
            tail_table[l, p] = (size, t_start, size, tp, base, shard)
            hr += hp
            tr += tp
        head_first[l], head_rec[l] = h_off, hr
        tail_first[l], tail_rec[l] = t_off, tr
        h_off += hr * n_expert
        t_off += tr * n_expert

    head_hdr = build_v2_header(
        len(layers), n_expert, 0, round(head_share * 1e6), True,
        paths, head_table, head_first, head_rec, slot_of,
    ) if args.heads_out else None
    tail_hdr = build_v2_header(
        len(layers), n_expert, round(bulk_share * 1e6), 1_000_000, False,
        paths, tail_table, tail_first, tail_rec, slot_of,
    )

    if args.heads_out:
        print(f"v2 heads [0..{head_share:.2f}]: {h_off / 2**30:.2f} GiB -> {args.heads_out}")
    print(f"v2 tails [{bulk_share:.2f}..1.00]: {t_off / 2**30:.2f} GiB -> {args.out}")
    if args.rank_inc:
        print(f"ordering experts by rank from {args.rank_inc}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    t_tmp = args.out.with_name(args.out.name + ".partial")
    t_tmp.unlink(missing_ok=True)
    t_fd = os.open(t_tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    if not set_nocow(t_fd):
        print("note: tails NOCOW not set (fine on xfs/ext4)")
    h_fd = -1
    h_tmp = None
    if args.heads_out:
        args.heads_out.parent.mkdir(parents=True, exist_ok=True)
        h_tmp = args.heads_out.with_name(args.heads_out.name + ".partial")
        h_tmp.unlink(missing_ok=True)
        h_fd = os.open(h_tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        set_nocow(h_fd)

    src = [os.open(p, os.O_RDONLY) for p in paths]
    max_proj = max(spans[l][p][2] * n_expert for l in layers for p in range(3))
    proj_buf = bytearray(max_proj)
    max_h_layer = max(head_rec[l] * n_expert for l in layers) if args.heads_out else 0
    max_t_layer = max(tail_rec[l] * n_expert for l in layers)
    h_buf = bytearray(max_h_layer) if args.heads_out else None
    t_buf = bytearray(max_t_layer)
    try:
        os.ftruncate(t_fd, t_off)
        write_all(t_fd, memoryview(tail_hdr), 0)
        if h_fd >= 0:
            os.ftruncate(h_fd, h_off)
            write_all(h_fd, memoryview(head_hdr), 0)
        with ThreadPoolExecutor(max_workers=2) as pool:
            for l in layers:
                h_view = memoryview(h_buf)[:head_rec[l] * n_expert] if h_buf is not None else None
                t_view = memoryview(t_buf)[:tail_rec[l] * n_expert]
                for p, (shard, base, size) in enumerate(spans[l]):
                    total_p = size * n_expert
                    pv = memoryview(proj_buf)[:total_p]
                    done = 0
                    while done < total_p:
                        got = os.preadv(src[shard], [pv[done:]], base + done)
                        if not got:
                            raise OSError("short read")
                        done += got
                    _, _, h_end, hp, _, _ = head_table[l, p]
                    _, t_start, _, tp, _, _ = tail_table[l, p]
                    h_poff = sum(head_table[l, q][3] for q in range(p))
                    t_poff = sum(tail_table[l, q][3] for q in range(p))
                    t_len = size - t_start
                    hr = head_rec[l]
                    tr = tail_rec[l]
                    for s in range(n_expert):
                        e = expert_at[l][s]
                        eb = e * size
                        if h_view is not None:
                            dst_h = s * hr + h_poff
                            h_view[dst_h:dst_h + h_end] = pv[eb:eb + h_end]
                        dst_t = s * tr + t_poff
                        t_view[dst_t:dst_t + t_len] = pv[eb + t_start:eb + size]
                    pv.release()
                futs = [pool.submit(write_all, t_fd, t_view, tail_first[l])]
                if h_fd >= 0 and h_view is not None:
                    futs.append(pool.submit(write_all, h_fd, h_view, head_first[l]))
                for f in futs:
                    f.result()
                t_view.release()
                if h_view is not None:
                    h_view.release()
                print(f"\r  packed layer {l + 1:2d}/{len(layers)}", end="", flush=True)
        os.fsync(t_fd)
        if h_fd >= 0:
            os.fsync(h_fd)
    finally:
        for fd in src:
            os.close(fd)
        os.close(t_fd)
        if h_fd >= 0:
            os.close(h_fd)
    os.replace(t_tmp, args.out)
    if h_tmp is not None:
        os.replace(h_tmp, args.heads_out)
    print("\ndone")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="first backbone GGUF shard")
    parser.add_argument("--out", type=Path, required=True,
                        help="output file on the second drive; link it as MODEL.gguf.expert-tails")
    parser.add_argument("--heads-out", type=Path, default=None,
                        help="optional v2 packed heads file on the first drive; link as MODEL.gguf.expert-heads")
    parser.add_argument("--head", type=float, default=0.5,
                        help="smallest share of each projection read from the first drive during decode (default 0.5)")
    parser.add_argument("--bulk-head", type=float, default=None,
                        help="optional v2 head share for bulk/prefill reads (<= --head); creates an overlapping band [bulk-head..head] on both drives")
    parser.add_argument("--rank-inc", type=Path, default=None,
                        help="optional v2 expert_rank.inc file; stores each layer's experts sorted hottest-first")
    args = parser.parse_args()
    if not 0.0 < args.head < 1.0:
        parser.error("--head must be between 0 and 1")
    paths = shards(args.model)
    spans, n_expert = expert_spans(paths)
    layers = sorted(spans)
    if layers != list(range(N_LAYER)):
        raise SystemExit(f"expected expert layers 0-{N_LAYER - 1}")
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
