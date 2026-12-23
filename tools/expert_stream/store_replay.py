#!/usr/bin/env python3
"""Replay an expert-store routing trace under the store's eviction rule.

Follows Store::Prepare (src/runtime/hip/expert_stream/store.cpp): decaying
use counts and their frequency class, the cycle shift of later layers, the
near misses whose ages restart (version 3 traces), scan-resistant admission,
the demand stage and its lent slots, victim lists of the lowest keep values
with their rebuild rules and the rescan without a batch's hits, and the cache
sizes later snapshots record. Prefetch adoption is not modeled: an adopted
expert counts as a demand miss.

  store_replay.py TRACE --validate          # recorded policy against the recorded hits
  store_replay.py TRACE max_class=7 max_class=4 max_class=3
  store_replay.py TRACE 'coverage=0.5:3:7'  # max_class 3 below half the expert bytes, else 7
  store_replay.py TRACE '' evict=belady evict=belady-bypass  # the offline optimum as a bound

A rule is a comma-separated list of Policy overrides (use_half_life,
use_cap, max_class, clock_rows, recent_rows, narrow_rows, demand_stage_rows)
or coverage=SHARE:BELOW:ABOVE, which picks max_class from the share of the
expert bytes the cache holds at each snapshot. evict=belady evicts the
expert whose next use is farthest (Belady's offline optimum, with the store's
admission); evict=belady-bypass also leaves a miss uncached when it is used
again later than that victim. The first rule is the base the
others are compared with; without rules, the trace's own policy.
"""
import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from expert_trace import NO, Prepare, records  # noqa: E402
import prefetch_sim  # noqa: E402

VICTIMS = 128        # store.cpp kVictims
VICTIMS_TICKS = 512  # store.cpp kVictimsTicks
LIVE_FLOOR = 1 << 30  # Policy::live_floor_bytes


@dataclass
class Snap:
    n_layer: int
    n_expert: int
    top_k: int
    tick: int
    cache_limit: int
    cache_bytes: int
    available: int
    chunk_bytes: int
    policy: dict
    class_bytes: list
    layer_class: list
    expert_bytes: list
    clock: np.ndarray
    slots: np.ndarray    # [n, 3] class, layer, expert (-1 free)
    uses: np.ndarray
    last: np.ndarray
    used_at: object      # None before version 3


def read_events(path):
    """[("S", Snap) | ("P", Prepare)] in file order; predictions are dropped."""
    events, top_k = [], None
    for kind, body in records(path):
        if kind == "H":
            if body < 2:
                raise SystemExit(f"{path}: version {body} traces record no policy")
        elif kind == "S":
            s = body
            L, E = s["n_layer"], s["n_expert"]
            fields = [("s", "<f8"), ("l", "<u8")] + ([("u", "<u8")] if s["version"] >= 3 else [])
            entries = np.frombuffer(s["entries"], np.dtype(fields))
            slots = np.frombuffer(s["slots"], "<u4").reshape(-1, 3).astype(np.int64)
            slots[slots == NO] = -1
            top_k = s["used"]
            events.append(("S", Snap(
                L, E, top_k, s["tick"], s["cache_limit"], s["cache_bytes"], s["available"], s["chunk_bytes"],
                s["policy"], s["class_bytes"], s["layer_class"], s["expert_bytes"],
                np.array(s["clock"], np.int64), slots,
                entries["s"].reshape(L, E).copy(), entries["l"].reshape(L, E).astype(np.int64),
                entries["u"].reshape(L, E).astype(np.int64) if s["version"] >= 3 else None)))
        elif kind == "P":
            n = body["n"]
            ids = np.frombuffer(body["ids"], "<i4").reshape(n, top_k)
            hits = np.frombuffer(body["hits"], "u1").reshape(n, top_k).astype(bool)
            ranked = np.frombuffer(body["ranked"], "<i4") if "ranked" in body else None
            events.append(("P", Prepare(body["t_start"], body["t_routes"], body["t_end"], body["layer"], n,
                                        body["read_wait"], body["demand"], body["adopted"], ids, hits,
                                        ranked=ranked)))
    if not events or events[0][0] != "S":
        raise SystemExit(f"{path}: no snapshot before the first prepare")
    return events


def protect_of(uses, max_class):
    out = np.ones_like(uses)
    ok = uses >= 1.0
    out[ok] = np.exp2(np.minimum(max_class, np.floor(np.log2(uses[ok]))))
    return out


def next_uses(events, n_layer, n_expert):
    """Per prepare index, the experts it routes; and the occurrence lists of
    each (layer, expert) over prepare indices, for Belady's rule."""
    occ = {}
    i = 0
    for kind, body in events:
        if kind != "P":
            continue
        for e in np.unique(body.ids[body.ids >= 0]):
            occ.setdefault((body.layer, int(e)), []).append(i)
        i += 1
    return {k: np.array(v, np.int64) for k, v in occ.items()}


class Store:
    def __init__(self, snap: Snap, policy: dict, coverage_rule=None, occ=None):
        self.p = dict(policy)
        self.evict = self.p.pop("evict", "store")
        self.occ = occ
        self.index = -1
        self.nxt = np.full((snap.n_layer, snap.n_expert), 1 << 40, np.int64)
        if occ is not None:
            for (l, e), v in occ.items():
                self.nxt[l, e] = v[0]
        self.coverage_rule = coverage_rule
        self.L, self.E, self.top_k = snap.n_layer, snap.n_expert, snap.top_k
        self.class_bytes = list(snap.class_bytes)
        self.layer_class = list(snap.layer_class)
        self.expert_bytes = np.array(snap.expert_bytes, np.int64)
        self.total_bytes = int(self.expert_bytes.sum()) * self.E
        self.chunk_bytes = snap.chunk_bytes
        self.uses = snap.uses.copy()
        self.last = snap.last.copy()
        self.used_at = snap.used_at.copy() if snap.used_at is not None else np.zeros_like(snap.last)
        self.clock = snap.clock.copy()
        self.tick = snap.tick
        self.prepare_layer, self.prepare_rows, self.class_bound = 0, 0, False
        self.load_slots(snap)
        self.set_limits(snap)
        self.apply_coverage_rule()

    # Slots and sizes.
    def load_slots(self, snap):
        self.s_class = snap.slots[:, 0].copy()
        self.s_layer = snap.slots[:, 1].copy()
        self.s_expert = snap.slots[:, 2].copy()
        self.slot_of = -np.ones((self.L, self.E), np.int64)
        self.free = [[] for _ in self.class_bytes]
        for i in range(len(self.s_class)):
            if self.s_layer[i] >= 0:
                self.slot_of[self.s_layer[i], self.s_expert[i]] = i
            else:
                self.free[self.s_class[i]].append(i)
        self.spare = [[] for _ in self.class_bytes]
        self.borrowed = []
        self.grow_failure = [None] * len(self.class_bytes)
        self.victims = [dict(built=0, built_layer=-1, class_bound=None, next=0, entries=[])
                        for _ in self.class_bytes]

    def set_limits(self, snap):
        self.cache_bytes = int(sum(self.class_bytes[c] for c in self.s_class))
        room = max(0, snap.available - LIVE_FLOOR)
        self.limit = min(snap.cache_limit, snap.cache_bytes + room)

    def coverage(self):
        return self.cache_bytes / self.total_bytes

    def apply_coverage_rule(self):
        if self.coverage_rule:
            share, below, above = self.coverage_rule
            self.p["max_class"] = below if self.coverage() < share else above
        self.protect = protect_of(self.uses, self.p["max_class"])

    def resize(self, snap):
        """A later snapshot (Fit, Release, Restore): its slot count per class,
        keeping each class's highest keep values (shrink_to), or free slots."""
        want = np.bincount(snap.slots[:, 0], minlength=len(self.class_bytes))
        keep_idx = []
        for c in range(len(self.class_bytes)):
            mine = np.nonzero(self.s_class == c)[0]
            if len(mine) <= want[c]:
                keep_idx.extend(mine.tolist())
                continue
            occ = mine[self.s_layer[mine] >= 0]
            if len(occ) > want[c]:
                k = self.keep(self.s_layer[occ], self.s_expert[occ])
                order = np.lexsort((occ, -k))  # highest keep first
                drop = occ[order[want[c]:]]
                self.slot_of[self.s_layer[drop], self.s_expert[drop]] = -1
                occ = occ[order[:want[c]]]
            freed = mine[self.s_layer[mine] < 0][: max(0, want[c] - len(occ))]
            keep_idx.extend(occ.tolist() + freed.tolist())
        keep_idx = np.array(sorted(keep_idx), np.int64)
        extra = []
        for c in range(len(self.class_bytes)):
            have = int((self.s_class[keep_idx] == c).sum()) if len(keep_idx) else 0
            extra += [(c, -1, -1)] * max(0, int(want[c]) - have)
        slots = np.concatenate([np.stack([self.s_class[keep_idx], self.s_layer[keep_idx],
                                          self.s_expert[keep_idx]], 1).reshape(-1, 3),
                                np.array(extra, np.int64).reshape(-1, 3)])
        snap_slots = Snap(**{**snap.__dict__, "slots": slots})
        self.load_slots(snap_slots)
        self.set_limits(snap)
        self.apply_coverage_rule()

    def sync(self, snap):
        """The recorded state, for --validate: slots, uses and ages as traced."""
        self.uses, self.last = snap.uses.copy(), snap.last.copy()
        if snap.used_at is not None:
            self.used_at = snap.used_at.copy()
        self.clock, self.tick = snap.clock.copy(), snap.tick
        self.load_slots(snap)
        self.set_limits(snap)
        self.apply_coverage_rule()

    def grow(self, c):
        if self.cache_bytes >= self.limit:
            return False
        slot_bytes = self.class_bytes[c]
        count = min(self.limit - self.cache_bytes, max(self.chunk_bytes, slot_bytes)) // slot_bytes
        if not count:
            return False
        start = len(self.s_class)
        self.s_class = np.concatenate([self.s_class, np.full(count, c, np.int64)])
        self.s_layer = np.concatenate([self.s_layer, -np.ones(count, np.int64)])
        self.s_expert = np.concatenate([self.s_expert, -np.ones(count, np.int64)])
        self.cache_bytes += count * slot_bytes
        self.free[c].extend(range(start + count - 1, start - 1, -1))
        return True

    # Eviction.
    def keep(self, layers, experts):
        age = (self.clock[layers] - self.used_at[layers, experts]).astype(np.float64)
        later = layers > self.prepare_layer
        shift = min(self.prepare_rows, self.p["clock_rows"])
        age[later] -= np.minimum(age[later], shift)
        return -age / self.protect[layers, experts]

    def rebuild_victims(self, own, skip_layer=None, skip_hits=None):
        v = self.victims[own]
        v.update(class_bound=self.class_bound, built_layer=self.prepare_layer, next=0, built=self.tick)
        occupied = self.s_layer >= 0
        if skip_layer is not None:
            occupied &= ~((self.s_layer == skip_layer) & skip_hits[np.maximum(self.s_expert, 0)])
        cand = np.nonzero(occupied & (self.s_class == own))[0]
        if not len(cand) or not self.class_bound:
            cand = np.concatenate([cand, np.nonzero(occupied & (self.s_class > own))[0]])
        if not len(cand):
            v["entries"] = []
            return
        sl, se = self.s_layer[cand], self.s_expert[cand]
        score = self.keep(sl, se)
        if self.class_bound:
            held = np.array(self.layer_class)[sl]
            cb = np.array(self.class_bytes, np.float64)
            bigger = held < self.s_class[cand]
            score[bigger] *= cb[self.s_class[cand][bigger]] / cb[held[bigger]]
        order = np.lexsort((np.arange(len(cand)), score))[:VICTIMS]
        v["entries"] = [(int(cand[i]), int(sl[i]), int(se[i]), int(self.last[sl[i], se[i]])) for i in order]

    def take_spare_or_evict(self, layer, hits, incoming=None):
        own = self.layer_class[layer]
        for c in range(own, len(self.spare)):
            if self.spare[c]:
                return self.spare[c].pop()
        if self.evict != "store":
            live = (self.s_layer >= 0) & (self.s_class >= own)
            live &= ~((self.s_layer == layer) & hits[np.maximum(self.s_expert, 0)])
            idx = np.nonzero(live)[0]
            if not len(idx):
                return None
            far = self.nxt[self.s_layer[idx], self.s_expert[idx]]
            j = int(np.argmax(far))
            if (self.evict == "belady-bypass" and incoming is not None
                    and self.nxt[layer, incoming] > far[j]):
                return None
            slot = int(idx[j])
            self.slot_of[self.s_layer[slot], self.s_expert[slot]] = -1
            self.s_layer[slot] = self.s_expert[slot] = -1
            return slot
        rebuilt = filtered = False
        while True:
            v = self.victims[own]
            if not rebuilt and (v["built"] == 0 or self.tick - v["built"] >= VICTIMS_TICKS
                                or v["class_bound"] != self.class_bound
                                or (self.prepare_rows > self.p["recent_rows"] and v["built_layer"] != self.prepare_layer)
                                or v["next"] >= len(v["entries"])):
                self.rebuild_victims(own)
                rebuilt = True
            while v["next"] < len(v["entries"]):
                slot, l, x, last = v["entries"][v["next"]]
                v["next"] += 1
                if (self.s_layer[slot] != l or self.s_expert[slot] != x or self.s_class[slot] < own
                        or self.last[l, x] != last or (l == layer and hits[x])):
                    continue
                self.slot_of[l, x] = -1
                self.s_layer[slot] = self.s_expert[slot] = -1
                return slot
            if not rebuilt:
                continue
            if not filtered:
                self.rebuild_victims(own, layer, hits)
                filtered = True
                continue
            return None

    def acquire(self, layer, allow_evict, hits, incoming=None):
        own = self.layer_class[layer]
        if not self.free[own] and self.grow_failure[own] != self.tick and not self.grow(own):
            self.grow_failure[own] = self.tick
        for c in range(own, len(self.free)):
            if self.free[c]:
                return self.free[c].pop()
        if not allow_evict:
            return None
        return self.take_spare_or_evict(layer, hits, incoming)

    def place(self, slot, layer, expert):
        self.s_layer[slot], self.s_expert[slot] = layer, expert
        self.slot_of[layer, expert] = slot

    # One prepare.
    def prepare(self, p: Prepare):
        """Returns the per-route hit mask before admission and the missed experts."""
        layer, n, ids = p.layer, p.n, p.ids
        P = self.p
        self.index += 1
        if self.occ is not None:
            for e in np.unique(ids[ids >= 0]):
                v = self.occ[(layer, int(e))]
                j = np.searchsorted(v, self.index, side="right")
                self.nxt[layer, int(e)] = v[j] if j < len(v) else 1 << 40
        for slot in self.borrowed:
            self.spare[self.s_class[slot]].append(slot)
        self.borrowed = []
        flat = ids.reshape(-1)
        valid = flat >= 0
        counts = np.bincount(flat[valid], minlength=self.E)
        tail = ids[n - min(n, P["recent_rows"]):].reshape(-1)
        recent = np.bincount(tail[tail >= 0], minlength=self.E)
        self.tick += 1
        self.prepare_layer, self.prepare_rows = layer, n
        now = self.clock[layer]
        resident = self.slot_of[layer] >= 0
        route_hits = np.zeros(flat.shape, bool)
        route_hits[valid] = resident[flat[valid]]
        routed = np.nonzero(counts)[0]
        idle = (now - self.used_at[layer, routed]).astype(np.float64)
        self.uses[layer, routed] = (self.uses[layer, routed] * np.exp2(-idle / P["use_half_life"])
                                    + np.minimum(counts[routed], P["use_cap"]))
        self.protect[layer, routed] = protect_of(self.uses[layer, routed], P["max_class"])
        self.used_at[layer, routed] = now
        self.last[layer, routed] = self.tick
        missing = np.zeros(self.E, bool)
        missing[routed] = ~resident[routed]
        hits = np.zeros(self.E, bool)
        hits[routed] = resident[routed]
        threshold = max(4, min(n, P["narrow_rows"]) // 32)
        admit = (n <= P["recent_rows"]) | (recent > 0) | (counts >= threshold)
        if p.ranked is not None and len(p.ranked):
            for e in p.ranked:
                e = int(e)
                if counts[e]:
                    continue
                idle = float(now - self.used_at[layer, e])
                self.uses[layer, e] *= 2.0 ** (-idle / P["use_half_life"])
                self.protect[layer, e] = protect_of(self.uses[layer, e:e + 1], P["max_class"])[0]
                self.used_at[layer, e] = now
                self.last[layer, e] = self.tick
        self.class_bound = n <= P["recent_rows"]
        miss_list = np.nonzero(missing)[0]
        placed = np.zeros(self.E, bool)

        def take(e, evict):
            slot = self.acquire(layer, evict, hits, e)
            if slot is None:
                return False
            self.place(slot, layer, e)
            hits[e] = True
            placed[e] = True
            return True

        stage_rows = min(self.E, P["demand_stage_rows"])
        if len(miss_list) > stage_rows:
            for e in miss_list:
                if admit[e]:
                    take(int(e), True)
        rows_used = 0
        staged = []
        for e in miss_list:
            e = int(e)
            if placed[e]:
                continue
            if rows_used < stage_rows:
                rows_used += 1
                staged.append(e)
                continue
            if take(e, False):
                continue
            placed[e] = True
            slot = self.take_spare_or_evict(layer, hits)
            if slot is not None:
                self.borrowed.append(slot)
        for e in miss_list:
            e = int(e)
            if placed[e]:
                continue
            slot = self.acquire(layer, bool(admit[e]), hits, e)
            if slot is not None:
                self.place(slot, layer, e)
        self.clock[layer] += min(n, P["clock_rows"])
        return route_hits.reshape(ids.shape), miss_list


def parse_rule(text, base):
    policy, coverage = dict(base), None
    for part in filter(None, text.split(",")):
        key, value = part.split("=", 1)
        if key == "evict":
            if value not in ("store", "belady", "belady-bypass"):
                raise SystemExit(f"evict={value}: store, belady or belady-bypass")
            policy["evict"] = value
        elif key == "coverage":
            share, below, above = (float(x) for x in value.split(":"))
            coverage = (share, below, above)
        elif key not in policy:
            raise SystemExit(f"unknown policy field {key!r}; known: {', '.join(policy)}")
        else:
            policy[key] = type(policy[key])(float(value))
    return policy, coverage


def run(events, policy, coverage, read_cost, validate=False):
    first = events[0][1]
    occ = next_uses(events, first.n_layer, first.n_expert) if policy.get("evict", "store") != "store" else None
    store = Store(first, policy, coverage, occ)
    a, b = read_cost
    out = dict(agree_d=0, routes_d=0, agree_p=0, routes_p=0, hit_d=0, miss_d_bytes=0, miss_p_bytes=0,
               stall_d=0.0, stall_p=0.0, tokens_d=0, shares=[])
    out["shares"].append(store.coverage())
    for kind, body in events[1:]:
        if kind == "S":
            (store.sync if validate else store.resize)(body)
            out["shares"].append(store.coverage())
            continue
        p = body
        route_hits, misses = store.prepare(p)
        mask = p.ids >= 0
        by = int(store.expert_bytes[p.layer]) * len(misses)
        overlap = (p.t_end - p.t_routes) - p.read_wait
        stall = max(0.0, (a + b * by if by else 0.0) - overlap)
        decode = p.n <= store.p["recent_rows"]
        agree = int(((route_hits == p.hits) & mask).sum())
        routes = int(mask.sum())
        if decode:
            out["agree_d"] += agree; out["routes_d"] += routes
            out["hit_d"] += int((route_hits & mask).sum())
            out["miss_d_bytes"] += by; out["stall_d"] += stall
            if p.layer == 0:
                out["tokens_d"] += p.n
        else:
            out["agree_p"] += agree; out["routes_p"] += routes
            out["miss_p_bytes"] += by; out["stall_p"] += stall
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trace", type=Path)
    parser.add_argument("rules", nargs="*", help="policy overrides per rule; the first is the base")
    parser.add_argument("--validate", action="store_true",
                        help="replay the recorded policy, resyncing at each snapshot, against the recorded hits")
    parser.add_argument("--narrow-rows", type=int, default=2048, help="Policy::narrow_rows (not traced)")
    parser.add_argument("--demand-stage-rows", type=int, default=64, help="Policy::demand_stage_rows (not traced)")
    args = parser.parse_args()
    events = read_events(args.trace)
    first = events[0][1]
    base = {k: first.policy[k] for k in ("use_half_life", "use_cap", "max_class", "clock_rows", "recent_rows")}
    base["use_cap"], base["clock_rows"], base["recent_rows"] = (int(base[k]) for k in ("use_cap", "clock_rows", "recent_rows"))
    base.update(narrow_rows=args.narrow_rows, demand_stage_rows=args.demand_stage_rows)
    prepares = [body for kind, body in events if kind == "P"]
    read_cost = prefetch_sim.fit_read_cost(prepares)
    snaps = sum(kind == "S" for kind, _ in events)
    print(f"{args.trace}: {len(prepares)} prepares, {snaps} snapshots, version 3 fields "
          f"{'present' if first.used_at is not None else 'absent (no near misses, ages from the seed)'}; "
          f"read cost {read_cost[0] / 1e6:.3f} ms + {read_cost[1] * 2**20 / 1e6:.4f} ms/MiB")
    if args.validate:
        o = run(events, base, None, read_cost, validate=True)
        print(f"recorded policy {base}: route hits reproduced, decode "
              f"{100 * o['agree_d'] / max(o['routes_d'], 1):.3f}% of {o['routes_d']}, prompt "
              f"{100 * o['agree_p'] / max(o['routes_p'], 1):.3f}% of {o['routes_p']}")
        return
    rules = args.rules or [""]
    ref = None
    for text in rules:
        policy, coverage = parse_rule(text, base)
        o = run(events, policy, coverage, read_cost)
        row = (o["miss_d_bytes"], o["miss_p_bytes"], o["stall_d"], o["stall_p"])
        ref = ref or row
        rel = lambda i: f"{100 * (row[i] / ref[i] - 1):+5.1f}%" if ref[i] else "  n/a"
        shares = ", ".join(f"{100 * s:.0f}%" for s in sorted(set(round(s, 3) for s in o["shares"])))
        print(f"{text or 'trace policy':28s} cached {shares:>12s}  decode hits {100 * o['hit_d'] / max(o['routes_d'], 1):5.2f}%  "
              f"reads decode {row[0] / 2**30:7.1f} GiB ({rel(0)}) prompt {row[1] / 2**30:6.1f} GiB ({rel(1)})  "
              f"stall decode {row[2] / 1e9:6.2f} s ({rel(2)}) prompt {row[3] / 1e9:6.2f} s ({rel(3)}) "
              f"total {(row[2] + row[3]) / 1e9:6.2f} s", flush=True)


if __name__ == "__main__":
    main()
