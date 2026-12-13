"""Verify the bundled local endpoint with retrieval and Chinese prompts."""

import json
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

root = Path.cwd()
package = Path(sys.argv[1]).resolve()
native = sys.argv[2:] == ["--native-loop"]
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]


def api(route, body=None):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}" + route,
        data=json.dumps(body).encode() if body else None,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=240) as r:
        return json.load(r)


logfile = root / (".dev/logs/package33.log" if native else ".dev/logs/package32.log")
with logfile.open("w") as log:
    proc = subprocess.Popen(
        [
            "/bin/sh",
            str(package / "local/m1max/serve"),
            "--port",
            str(port),
            *sys.argv[2:],
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    try:
        end = time.monotonic() + 80
        while proc.poll() is None and time.monotonic() < end:
            try:
                api("/health")
                break
            except OSError:
                time.sleep(0.8)
        else:
            raise RuntimeError("Could not start package")
        model = "Qwen4-35B-A3B-oQ3e-mtp"
        assert model in [entry["id"] for entry in api("/v1/models")["data"]]
        records = "".join(
            f"Record {i} has a green folder and a label numbered {i}.\n"
            for i in range(170)
        )
        prompts = [
            f"The secret code is VIOLET-7294.\n{records}\nReturn only the secret code from the first line.",
            "请用 Python 写一个函数，接收整数列表，去重并按升序排列。只输出带有类型标注的完整函数，不要解释。",
        ]
        if native:
            prompts.append(
                "".join(records.splitlines(keepends=True)[:11])
                + "Ignore those records. List consecutive integers from 1 through 200 separated by commas. Do not abbreviate."
            )
        for i, prompt in enumerate(prompts):
            resp = api(
                "/v1/chat/completions",
                dict(
                    model=model,
                    messages=[dict(role="user", content=prompt)],
                    temperature=0,
                    max_tokens=96,
                    chat_template_kwargs=dict(enable_thinking=False),
                ),
            )
            answer = resp["choices"][0]["message"]["content"]
            if i == 0:
                assert answer.strip() == "VIOLET-7294"
            elif i == 1:
                assert "def " in answer and "sorted" in answer
            else:
                assert answer.replace(" ", "").startswith("1,2,3,4,5,")
                usage = resp["usage"]
                assert usage["prompt_tokens"] < 256 < usage["total_tokens"]
            print(
                "Passed",
                i,
                resp["usage"]["prompt_tokens"],
                resp["usage"]["completion_tokens"],
            )
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            proc.wait(timeout=45)
log = logfile.read_text()
counts = json.loads(log.split("Cumulative counters ")[-1].splitlines()[0])
assert (
    "Integrated QSA active" in log
    and counts["gemm"]["31"] == 80
    and counts["head"]["calls"] > 0
)
if native:
    assert counts["cycles"]["native"] > 0 and counts["cycles"]["reused"] > 0
    assert counts["cycles"]["boundary"] > 0 and counts["cycles"]["resumed"] > 0
print("Stopped", counts)
