import numpy as np
import pytest
from core import jobs, pack, plan, run
from engine import first


@pytest.mark.parametrize("m,n,k", [(1, 4, 16), (7, 12, 64), (17, 1024, 2048)])
def test_integer_reference(m, n, k):
    rng = np.random.default_rng(42)
    x = rng.integers(-128, 128, (m, k), dtype=np.int8)
    w = rng.integers(-128, 128, (n, k), dtype=np.int8)
    out = np.empty((m, n), np.int32)
    run(x, pack(w), out, jobs(m))
    np.testing.assert_array_equal(out, x.astype(np.int32) @ w.T)


def test_tail():
    assert list(plan(3583, True)) == [(2048, True), (1024, True), (511, False)]
    assert list(plan(4608, True)) == [(2048, True), (2048, True), (512, True)]
    assert list(plan(3583, False)) == [(2048, True), (1535, False)]
    assert list(plan(511, True)) == [(511, False)]
    assert list(plan(0, True)) == []


def test_histories():
    assert first([32], [760, 21]) == 1
    assert first([32, 19], [32]) == 2
    assert first([32, 19], [32, 19]) is None
