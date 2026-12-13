from contextlib import asynccontextmanager
from unittest.mock import patch

import bench_resources as br


@asynccontextmanager
async def traced(lib, mx, trace, serial):
    calls = []

    def intervals(path):
        for line in path.read_text().splitlines():
            _, host, a, b, names = line.split("\t", 4)
            if float(b) > float(a):
                calls.append(
                    (
                        float(a),
                        float(b),
                        float(host),
                        names.count("|") + 1 if names else 0,
                    )
                )
        calls.sort()
        return [(a, b) for a, b, _, _ in calls]

    with patch.object(br, "intervals", intervals):
        async with br.request_stats(lib, mx, trace, serial) as resource:
            yield resource
    resource["submit"] = [(h, count) for _, _, h, count in calls]
