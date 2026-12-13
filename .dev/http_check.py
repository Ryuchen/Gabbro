import json
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

base = Path(".dev").resolve()
assert Path.home() == base / "home"
url = "http://127.0.0.1:18080"


def http(endpoint, body=None):
    req = urllib.request.Request(
        url + endpoint,
        data=json.dumps(body).encode() if body else None,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.load(r)


with (base / ("logs/http-decode.log" if sys.argv[1:] else "logs/http35.log")).open(
    "w"
) as log:
    proc = subprocess.Popen(
        [sys.executable, "-u", ".dev/serve_qwen4.py", *sys.argv[1:]],
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    try:
        until = time.monotonic() + 80
        while proc.poll() is None and time.monotonic() < until:
            try:
                http("/health")
            except OSError:
                time.sleep(1)
            else:
                break
        else:
            raise RuntimeError("Developer server failed to start")
        ids = [m["id"] for m in http("/v1/models")["data"]]
        print("models", ids, flush=True)
        model = "Qwen4-35B-A3B-oQ3e-mtp"
        assert model in ids
        response = http(
            "/v1/completions",
            dict(
                model=model,
                prompt="The capital of France is",
                temperature=0,
                max_tokens=12,
            ),
        )
        print(response["choices"][0]["text"][:150], response.get("usage"), flush=True)
        assert response["choices"][0]["text"].strip()
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            proc.wait(timeout=45)
