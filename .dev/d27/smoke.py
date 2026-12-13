"""Start the isolated D27 profile, check two requests and stop it."""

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
kind = sys.argv[1]
port = 0
logfile = D / "logs/d27-http.log"


def api(route, body=None):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}" + route,
        data=json.dumps(body).encode() if body else None,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=240) as r:
        return json.load(r)


def main():
    global port
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    data = []
    with logfile.open("w") as log:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-u",
                ".dev/d27/serve27.py",
                "--port",
                str(port),
                "--mode",
                kind,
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
    assert all(r["expected"] == r["actual"].strip() for r in data)
    assert "D27 direct QSA active" in logfile.read_text()
    counts = json.loads(logfile.read_text().split("D27 kernels ")[-1].splitlines()[0])
    if kind != "base":
        assert sum(v for k, v in counts.items() if k.startswith("head")) > 0
    if kind in ("both", "refresh"):
        assert sum(v for k, v in counts.items() if k.startswith("moe")) > 0
    print(counts)
    if kind == "prose":
        calls = int(logfile.read_text().split("D27 split calls ")[-1].splitlines()[0])
        assert calls > 0
        print("split calls", calls)
    (D / "results/d27" / f"http-{kind}.json").write_text(json.dumps(data))


if __name__ == "__main__":
    main()
