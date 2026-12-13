"""Start the isolated hybrid profile, check two requests and stop it."""

import json
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

D = Path(__file__).resolve().parents[1]
assert Path.home() == D / "home"
kind = sys.argv[1] if len(sys.argv) > 1 else "fp16"
if kind not in ("fp16", "int8", "int8-a8"):
    raise SystemExit("Unsupported mode")
port = 18082
logfile = D / f"logs/d11http-{kind}.log"


def api(route, body=None):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}" + route,
        data=json.dumps(body).encode() if body else None,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=240) as r:
        return json.load(r)


def main():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port))
    data = []
    with logfile.open("w") as log:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-u",
                ".dev/serve_qwen4.py",
                "--ane",
                kind,
                "--ane-trace",
                "--mtp",
                "prose",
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
                raise RuntimeError("Hybrid server failed to start")
            model = "Qwen4-35B-A3B-oQ3e-mtp"
            assert model in [m["id"] for m in api("/v1/models")["data"]]
            for size, code in [(170, "VIOLET-7294"), (1, "EMBER-5179")]:
                records = "".join(
                    f"Record {i} has a green folder and a label numbered {i}.\n"
                    for i in range(size)
                )
                prompt = f"The secret code is {code}.\n{records}\nReturn only the secret code from the first line."
                body = dict(
                    model=model,
                    messages=[dict(role="user", content=prompt)],
                    temperature=0,
                    max_tokens=32,
                    chat_template_kwargs=dict(enable_thinking=False),
                )
                r = api("/v1/chat/completions", body)
                text = r["choices"][0]["message"]["content"]
                row = dict(expected=code, actual=text, usage=r["usage"])
                data.append(row)
                print(row, flush=True)
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                proc.wait(timeout=60)
    profiles = [
        json.loads(line.split("ANE_MEASURE ")[1])
        for line in logfile.read_text().splitlines()
        if "ANE_MEASURE " in line
    ]
    print(profiles, flush=True)
    (
        D / "results/d11" / ("http.json" if kind == "fp16" else f"http-{kind}.json")
    ).write_text(json.dumps(dict(data=data, profiles=profiles)))
    assert (
        len(profiles) == 2
        and profiles[0]["gdn"]["operations"] >= 30
        and profiles[1]["gdn"]["operations"] == 0
    )
    if kind.startswith("int8"):
        assert profiles[0]["gpu_bits"] == {"8": 30} and profiles[1]["gpu_bits"] == {}
        assert profiles[0]["activation_quantized"] == (kind == "int8-a8")
    assert all(r["expected"] == r["actual"].strip() for r in data)


if __name__ == "__main__":
    main()
