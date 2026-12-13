import ctypes as c
import psutil, time

# Only total CPU time, no per-thread data or command lines.
ids = [p.pid for p in psutil.process_iter(["name"]) if p.info["name"] == "Orca Agents"]
if not ids:
    raise SystemExit("process not active")
lib = c.CDLL(None)


class Scale(c.Structure):
    _fields_ = [("num", c.c_uint32), ("den", c.c_uint32)]


b = Scale()
lib.mach_timebase_info(c.byref(b))
tick = b.num / b.den * 1e-9


def sample():
    s = 0
    for pid in ids:
        a = (c.c_uint64 * 96)()
        if lib.proc_pid_rusage(pid, 6, c.byref(a)) != 0:
            return None
        s += a[2] + a[3]
    return s * tick


t = time.monotonic()
x = sample()
for _ in range(1740):
    time.sleep(0.1)
    y = sample()
    u = time.monotonic()
    if x == None or y == None:
        break
    print(round(t, 6), round(u, 6), round((y - x) / (u - t), 4), flush=True)
    t, x = u, y
