"""Headless checks for app.py (no browser).

1. Runs the full app script in-process with streamlit.testing.AppTest, feeding
   sample_episode.csv (and a CSV with a missing column) through a patched file uploader.
2. Starts `streamlit run app.py --server.headless true` for a few seconds, checks the
   health endpoint, then stops the server.

Usage:  python check_app.py
"""
import io
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from unittest import mock

if "HF_HOME" not in os.environ and os.path.isdir(r"D:\hf_cache"):
    os.environ["HF_HOME"] = r"D:\hf_cache"

import streamlit as st
from streamlit.testing.v1 import AppTest

HERE = Path(__file__).resolve().parent


class _Upload(io.BytesIO):
    def __init__(self, data: bytes, name: str):
        super().__init__(data)
        self.name = name
        self.size = len(data)


def run_app_with(data: bytes, name: str):
    fake = lambda *a, **k: _Upload(data, name)  # noqa: E731
    with mock.patch.object(st, "file_uploader", fake):
        at = AppTest.from_file(str(HERE / "app.py"), default_timeout=600)
        at.run()
    return at


def apptest_checks():
    at = run_app_with((HERE / "sample_episode.csv").read_bytes(), "sample_episode.csv")
    assert not at.exception, at.exception
    errors = [e.value for e in at.error]
    assert not errors, errors
    assert len(at.dataframe) >= 1, "prediction table missing"
    subheaders = [s.value for s in at.subheader]
    print("sample CSV ok; sections:", subheaders)
    print("warnings:", [w.value for w in at.warning])

    bad = "start_s,text\n0,abc\n".encode("utf-8")
    at = run_app_with(bad, "bad.csv")
    msgs = [e.value for e in at.error]
    assert msgs and "transcript" in msgs[0], msgs
    print("missing-column error ok:", msgs[0])


def server_check(port=8599, wait_s=90):
    cmd = [sys.executable, "-m", "streamlit", "run", str(HERE / "app.py"),
           "--server.headless", "true", "--server.port", str(port),
           "--browser.gatherUsageStats", "false"]
    proc = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    ok = False
    try:
        t0 = time.time()
        while time.time() - t0 < wait_s:
            try:
                with urllib.request.urlopen(f"http://localhost:{port}/_stcore/health",
                                            timeout=2) as r:
                    body = r.read().decode()
                    if r.status == 200:
                        ok = True
                        print(f"server healthy after {time.time() - t0:.1f} s: {body}")
                        break
            except Exception:  # noqa: BLE001
                time.sleep(1)
    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
    assert ok, "streamlit server did not become healthy"


if __name__ == "__main__":
    apptest_checks()
    server_check()
    print("APP CHECKS PASSED")
