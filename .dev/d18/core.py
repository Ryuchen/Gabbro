import ctypes as ct
import subprocess
from pathlib import Path

import numpy as np

from omlx._torch_stub import install

install()

D = Path(__file__).resolve().parents[1]
assert Path.home() == D / "home"
OUT = D / "results/d18"


def hw(name):
    return int(subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw." + name]))


P = hw("perflevel0.physicalcpu")
CLUSTERS = P // hw("perflevel0.cpusperl2")
L2 = hw("perflevel0.l2cachesize")
assert hw("optional.arm.FEAT_DotProd")
lib = ct.CDLL(str(D / "d18/neon.dylib"))
dot = lib.dot4
dot.argtypes = [
    np.ctypeslib.ndpointer(t, flags="C_CONTIGUOUS")
    for t in (np.int8, np.int8, np.int32)
] + [ct.c_int] * 4
dot.restype = ct.c_int


def pack(w):
    n, k = w.shape
    return np.ascontiguousarray(w.reshape(n // 4, 4, k // 16, 16).transpose(0, 2, 1, 3))


def run(x, w, y, workers):
    m, k = x.shape
    assert w.shape == (y.shape[1] // 4, k // 16, 4, 16) and y.shape[0] == m
    if dot(x, w, y, m, y.shape[1], k, workers):
        raise ValueError("Invalid SDOT shape or parallelism")


def jobs(rows, n=1024, k=2048):
    per = max(64, (3 * L2 // 4 - 2 * n * k) // (2 * (k + n)))
    return min(
        P, max(CLUSTERS, CLUSTERS * ((rows + per * CLUSTERS - 1) // (per * CLUSTERS)))
    )


def plan(length, dynamic):
    while length:
        block = next(
            (b for b in ((2048, 1024, 512) if dynamic else (2048,)) if length >= b), 0
        )
        yield block or length, bool(block)
        length -= block or length
