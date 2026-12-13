"""A bounded cache of original packed PLE rows, scoped to one immutable MLX table."""

from threading import Lock

import numpy as np


class HotRows:
    def __init__(self, table, budget=32 * 2**20, *, compact=True):
        if budget < 0:
            raise ValueError("negative cache budget")
        self.table = table
        self.budget = budget
        self.lock = Lock()
        self.keys = np.empty(
            0, np.int32 if compact and table.shard_offsets[-1] <= 2**31 else np.int64
        )
        self.age = np.empty(0, np.int64)
        self.data = {}
        self.tick = 0
        self.reset_stats()

    def reset_stats(self):
        with self.lock:
            self.stats = dict(requested=0, hits=0, distinct_reads=0, evicted=0)

    def snapshot(self):
        with self.lock:
            return dict(
                **self.stats,
                entries=self.keys.size,
                retained_bytes=self.keys.nbytes
                + self.age.nbytes
                + sum(a.nbytes for a in self.data.values()),
                budget=self.budget,
            )

    def fetch(self, table, host, plan, original):
        if table is not self.table:
            raise ValueError("different embedding table")
        with self.lock:
            unique, rev, counts = np.unique(
                host, return_inverse=True, return_counts=True
            )
            pos = np.searchsorted(self.keys, unique)
            hit = pos < self.keys.size
            hit[hit] = self.keys[pos[hit]] == unique[hit]
            missed = unique[~hit]
            self.tick += 1
            if missed.size:
                fresh = original(table, missed, table._plan(missed))
                if self.data and any(
                    (a.dtype, a.shape[1:])
                    != (self.data[k].dtype, self.data[k].shape[1:])
                    for k, a in fresh.items()
                ):
                    raise ValueError("inconsistent table layout")
                merged = {
                    k: np.empty((unique.size, a.shape[1]), a.dtype)
                    for k, a in fresh.items()
                }
                for k, arr in merged.items():
                    arr[~hit] = fresh[k]
                    if hit.any():
                        arr[hit] = self.data[k][pos[hit]]
                result = {k: a[rev] for k, a in merged.items()}
                self._retain(unique, counts, hit, pos, merged)
            else:
                result = {k: a[pos[rev]] for k, a in self.data.items()}
                self.age[pos] = self.tick
            self.stats["requested"] += int(host.size)
            self.stats["hits"] += int(counts[hit].sum())
            self.stats["distinct_reads"] += int(missed.size)
            return result

    def _retain(self, unique, counts, hit, pos, merged):
        unique = unique.astype(self.keys.dtype, copy=False)
        width = (
            self.keys.itemsize
            + self.age.itemsize
            + sum(a.strides[0] for a in merged.values())
        )
        capacity = self.budget // width
        if not capacity:
            return
        # Admit frequent rows first when one request exceeds the whole budget.
        retained_hits = hit.sum()
        if unique.size > capacity:
            admitted = np.argpartition(counts + hit, -capacity)[-capacity:]
            admitted.sort()
            retained_hits = hit[admitted].sum()
            unique = unique[admitted]
            merged = {k: a[admitted] for k, a in merged.items()}
        old = np.ones(self.keys.size, bool)
        old[pos[hit]] = False
        keep = np.flatnonzero(old)
        spare = capacity - unique.size
        if keep.size > spare:
            keep = (
                keep[np.argpartition(self.age[keep], -spare)[-spare:]]
                if spare
                else keep[:0]
            )
        self.stats["evicted"] += int(self.keys.size - keep.size - retained_hits)
        if not keep.size:
            self.keys = unique.copy()
            self.age = np.full(unique.size, self.tick, np.int64)
            self.data = merged
            return
        keys = np.concatenate((self.keys[keep], unique))
        order = np.argsort(keys)
        self.keys = keys[order]
        self.age = np.concatenate(
            (self.age[keep], np.full(unique.size, self.tick, np.int64))
        )[order]
        self.data = {
            k: np.concatenate((self.data[k][keep], a))[order] for k, a in merged.items()
        }
