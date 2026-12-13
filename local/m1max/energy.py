"""Read macOS IOReport counters without changing system power settings."""

import ctypes as c
import time

P = c.c_void_p
INT64 = c.c_int64
cf = c.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
io = c.CDLL("/usr/lib/libIOReport.dylib")


def bind(lib, name, result, *args):
    f = getattr(lib, name)
    f.argtypes = args
    f.restype = result
    return f


string = bind(cf, "CFStringCreateWithCString", P, P, c.c_char_p, c.c_uint32)
convert = bind(cf, "CFStringGetCString", c.c_bool, P, c.c_char_p, INT64, c.c_uint32)
get = bind(cf, "CFDictionaryGetValue", P, P, P)
length = bind(cf, "CFArrayGetCount", INT64, P)
at = bind(cf, "CFArrayGetValueAtIndex", P, P, INT64)
release = bind(cf, "CFRelease", None, P)
channels = bind(io, "IOReportCopyChannelsInGroup", P, P, P, INT64, INT64, INT64)
subscribe = bind(io, "IOReportCreateSubscription", P, P, P, c.POINTER(P), INT64, P)
sample = bind(io, "IOReportCreateSamples", P, P, P, P)
diff = bind(io, "IOReportCreateSamplesDelta", P, P, P, P)
read = bind(io, "IOReportSimpleGetIntegerValue", INT64, P, INT64)
name = bind(io, "IOReportChannelGetChannelName", P, P)
unit = bind(io, "IOReportChannelGetUnitLabel", P, P)
subgroup = bind(io, "IOReportChannelGetSubGroup", P, P)


def text(p):
    buf = c.create_string_buffer(512)
    return buf.value.decode() if p and convert(p, buf, len(buf), 0x8000100) else ""


class Meter:
    def __init__(self):
        g = string(None, b"Energy Model", 0x8000100)
        self.key = string(None, b"IOReportChannels", 0x8000100)
        self.group = channels(g, None, 0, 0, 0)
        release(g)
        if not self.group:
            raise RuntimeError("No Energy Model group")
        self.subscribed = P()
        self.token = subscribe(None, self.group, c.byref(self.subscribed), 0, None)
        if not self.token:
            raise RuntimeError("IOReport subscription failed")
        self.prev = sample(self.token, self.group, None)
        self.start = time.perf_counter()
        if not self.prev:
            raise RuntimeError("No samples")

    def interval(self):
        new = sample(self.token, self.group, None)
        end = time.perf_counter()
        if not new:
            raise RuntimeError("No samples")
        delta = diff(self.prev, new, None)
        release(self.prev)
        self.prev = new
        elapsed = end - self.start
        self.start = end
        if not delta:
            raise RuntimeError("No delta")
        out = []
        try:
            a = get(delta, self.key)
            if not a:
                raise RuntimeError("No channels")
            for j in range(length(a)):
                row = at(a, j)
                out.append(
                    (
                        text(subgroup(row)),
                        text(name(row)),
                        text(unit(row)),
                        read(row, 0),
                    )
                )
        finally:
            release(delta)
        return elapsed, out


if __name__ == "__main__":
    meter = Meter()
    time.sleep(0.6)
    dt, raw = meter.interval()
    print(dt, len(raw))
    for line in raw:
        print(line)
