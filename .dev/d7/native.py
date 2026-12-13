import ctypes as c
from pathlib import Path
import sys
from omlx.patches import live_rows as lr, module_cache as mc

lib = c.PyDLL(str(Path(__file__).with_name("bridge.dylib")))
O = c.py_object


class Def(c.Structure):
    _fields_ = [
        ("name", c.c_char_p),
        ("method", c.c_void_p),
        ("flags", c.c_int),
        ("doc", c.c_char_p),
    ]


def make(api, types, *args):
    api.argtypes = types
    api.restype = O
    return api(*args)


orig = mc.cached_per_module
old = lr._LiveKernel.__call__
lib.init.argtypes = [O]
lib.init.restype = None
lib.init((lr._current, None, "_plain", old, orig, "_training", "__dict__"))
lib.hits.restype = c.c_uint64
desc = Def(b"__call__", c.cast(lib.launch, c.c_void_p), 3, None)
fn = Def(b"cached_per_module", c.cast(lib.cache, c.c_void_p), 130, None)
launch = make(
    c.pythonapi.PyDescr_NewMethod, [O, c.POINTER(Def)], lr._LiveKernel, c.byref(desc)
)
cache = make(
    c.pythonapi.PyCFunction_NewEx, [c.POINTER(Def), O, O], c.byref(fn), None, None
)


def change(mode):
    assert mode in ("plain", "rust")
    lr._LiveKernel.__call__ = launch if mode == "rust" else old
    for name, m in tuple(sys.modules.items()):
        if m is None or not name.startswith(("omlx.", "mlx_vlm.")):
            continue
        f = vars(m).get("cached_per_module")
        if f is orig or f is cache:
            m.cached_per_module = cache if mode == "rust" else orig


def counts():
    return [lib.hits(i) for i in range(4)]
