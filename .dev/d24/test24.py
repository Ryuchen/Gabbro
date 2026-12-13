from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from bench_resources import coverage, process_stats
from hot24 import HotRows
from stats24 import union


class Table:
    shard_offsets = (0, 160003584)

    def __init__(self):
        self.read = []

    def _plan(self, ids):
        return ids // 64

    def load(self, ids, plan):
        np.testing.assert_array_equal(plan, ids // 64)
        self.read.append(ids.tolist())
        return packed(ids)


def packed(ids):
    raw = ids[:, None] + np.arange(16)[None, :]
    return {
        0: raw.astype(np.uint32),
        1: raw[:, :4].astype(np.uint16),
        2: (raw[:, :4] ^ 0x8000).astype(np.uint16),
    }


def compare(bank, values):
    ids = np.asarray(values, dtype=np.int64)
    t = bank.table
    actual = bank.fetch(t, ids, t._plan(ids), Table.load)
    for k, data in packed(ids).items():
        assert actual[k].dtype == data.dtype and actual[k].tobytes() == data.tobytes()
    return actual


def test_duplicate_and_partial():
    t = Table()
    bank = HotRows(t)
    copy = compare(bank, [100, 0, 100, 159999999])
    copy[0][:] = 0
    compare(bank, [1, 0, 100, 1, 1, 159999999])
    assert t.read == [[0, 100, 159999999], [1]]
    assert bank.snapshot()["hits"] == 3
    bank.reset_stats()
    compare(bank, [159999999, 0])
    assert len(t.read) == 2 and bank.snapshot()["hits"] == 2


def test_keep_recent():
    t = Table()
    c = HotRows(t, 184)
    for group in ([2, 1], [1], [3], [1], [2]):
        compare(c, group)
    assert t.read == [[1, 2], [3], [2]] and c.snapshot()["evicted"] == 2


def test_frequency():
    c = HotRows(Table(), 92)
    compare(c, [2, 1, 1, 1, 1, 3])
    compare(c, [1])
    assert c.table.read == [[1, 2, 3]]


def test_table_isolation():
    c = HotRows(Table())
    compare(c, [1, 2, 3])
    with pytest.raises(ValueError, match="different"):
        c.fetch(Table(), np.array([2]), None, Table.load)


def test_wide_table():
    t = Table()
    t.shard_offsets = (0, 2**32 + 1)
    c = HotRows(t)
    compare(c, [0, 2**32, 2**31])
    compare(c, [2**32, 2**31, 0])
    assert t.read == [[0, 2**31, 2**32]]


def test_failed_read():
    c = HotRows(Table())
    compare(c, [0, 1])

    def fail(*args):
        raise OSError("truncated")

    with pytest.raises(OSError):
        c.fetch(c.table, np.array([2]), None, fail)
    compare(c, [0, 2, 1])
    assert c.table.read == [[0, 1], [2]]


@pytest.mark.parametrize("budget", [0, 91, 92, 1024, 32768, 33554432])
def test_bounded_and_exact(budget):
    c = HotRows(Table(), budget)
    rng = np.random.default_rng(42)
    for _ in range(32):
        compare(c, rng.integers(0, 512, 256))
        assert c.snapshot()["retained_bytes"] <= budget


def test_parallel_calls():
    c = HotRows(Table(), 2048)
    with ThreadPoolExecutor(4) as pool:
        calls = [pool.submit(compare, c, np.arange(i, i + 16)) for i in range(32)]
        for fut in calls:
            fut.result()
    assert c.snapshot()["requested"] == 512


def test_capacity():
    ids = np.arange(350547, dtype=np.int64)
    compact = HotRows(Table())
    wide = HotRows(Table(), compact=False)
    for bank in (compact, wide):
        for chunk in np.array_split(ids, 4):
            compare(bank, chunk)
    assert compact.snapshot()["evicted"] == 0
    assert compact.snapshot()["retained_bytes"] == 350547 * 92
    assert wide.snapshot()["evicted"] == 1022


def test_timing_union():
    windows = union([(1, 3), (2, 5), (2, 3), (7, 8)])
    assert coverage(windows, 2, 7.5) == 3500


def test_process():
    with process_stats() as stats:
        sum(range(1, 100))
    assert stats["footprint_peak"] >= stats["footprint_start"] > 0
    assert stats["disk_read"] >= 0 and stats["disk_write"] >= 0
