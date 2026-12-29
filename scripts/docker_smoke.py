"""Smoke-test the API image: build it, serve a tiny run from it, call every endpoint.

Usage: uv run python scripts/docker_smoke.py [--no-build] [--image counterflow-api]

The run is the tests' tiny randomly initialized model (tests/tiny.py), saved the way
scripts/train.py saves one and mounted read-only at /models/run. Checks:
- /healthz answers within --timeout s and the image's HEALTHCHECK reports healthy
- /model reports the mounted run (layout, params, device cpu)
- /simulate with and without an order returns 200, with 0 invalid book states per stream
Exit 1 on any failure; the container is removed either way.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from tiny import Tiny, save_run, tiny

from counterflow.book import book_at, replay


def request_body(t: Tiny, **kw: object) -> dict:
    """Snapshot 40 messages before the end of the synthetic stream, the rest as updates."""
    ts = replay(t.events).states["ts_ns"].to_numpy()
    cut = int(ts[-40])
    b = book_at(t.events, cut)
    ups = t.events.filter((pl.col("exchange_ts_ns") >= cut) & (pl.col("flags") == 0))
    d = {"book": {"ts_ns": cut - 1,
                  "bids": [{"price": int(p), "size": int(s)} for p, s in b.sides[0].items()],
                  "asks": [{"price": int(p), "size": int(s)} for p, s in b.sides[1].items()]},
         "updates": [{"side": "bid" if r[0] == 0 else "ask", "price": r[1], "size": r[2],
                      "ts_ns": r[3]} for r in ups.select("side", "price", "size",
                                                          "exchange_ts_ns").iter_rows()],
         "horizon_s": 1.0, "n_streams": 2, "seed": 1}
    d.update(kw)
    return d


def call(url: str, body: dict | None = None) -> tuple[int, dict]:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, {"error": e.read().decode()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="counterflow-api")
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--port", type=int, default=18000)
    ap.add_argument("--timeout", type=float, default=90.0)
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    if not args.no_build:
        t0 = time.time()
        subprocess.run(["docker", "build", "-q", "-t", args.image, str(root)], check=True)
        print(f"build: {time.time() - t0:.0f}s")
    size = subprocess.run(["docker", "image", "inspect", "-f", "{{.Size}}", args.image],
                          capture_output=True, text=True, check=True).stdout.strip()
    print(f"image: {args.image}, {int(size) / 1e9:.2f} GB")

    t = tiny()
    failures: list[str] = []
    with tempfile.TemporaryDirectory(prefix="cf-smoke-") as tmp:
        run = save_run(t, Path(tmp) / "run")
        for p in (Path(tmp), run, *run.iterdir()):  # the container runs as uid 10001
            p.chmod(0o755 if p.is_dir() else 0o644)
        cid = subprocess.run(
            ["docker", "run", "-d", "--rm", "-p", f"127.0.0.1:{args.port}:8000",
             "-v", f"{run}:/models/run:ro", args.image],
            capture_output=True, text=True, check=True).stdout.strip()
        base = f"http://127.0.0.1:{args.port}"
        try:
            t0, up = time.time(), False
            while time.time() - t0 < args.timeout:
                try:
                    up = call(base + "/healthz") == (200, {"status": "ok"})
                except (urllib.error.URLError, ConnectionError, OSError):
                    up = False
                if up:
                    break
                time.sleep(1)
            print(f"healthz: {'ok' if up else 'NO ANSWER'} after {time.time() - t0:.0f}s")
            if not up:
                failures.append("healthz")
                logs = subprocess.run(["docker", "logs", cid], capture_output=True, text=True)
                print(logs.stdout[-2000:], logs.stderr[-2000:])
                return 1

            code, info = call(base + "/model")
            print(f"model: {code} {info}")
            if code != 200 or info.get("layout") != "touch_dt" or info.get("device") != "cpu" \
                    or info.get("params") != t.model.n_params():
                failures.append("model")

            for name, kw in [("simulate", {}),
                             # small enough not to empty a side of the tiny synthetic book
                             # (a larger order leaves it one-sided, and the decoder then
                             # counts every later event as invalid)
                             ("simulate+order", {"order": {"side": "buy", "size": 2 * 10**6,
                                                           "delay_ms": 300}})]:
                t1 = time.time()
                code, d = call(base + "/simulate", request_body(t, **kw))
                arms = [d.get("without_order"), d.get("with_order")] if code == 200 else []
                invalid = [s["invalid"] for a in arms if a for s in a["stats"]]
                print(f"{name}: {code} in {time.time() - t1:.1f}s, invalid per stream {invalid}"
                      + ("" if code == 200 else f" {d}"))
                if code != 200 or any(invalid) or not invalid:
                    failures.append(name)

            health = ""
            for _ in range(int(args.timeout)):
                health = subprocess.run(
                    ["docker", "inspect", "-f", "{{.State.Health.Status}}", cid],
                    capture_output=True, text=True).stdout.strip()
                if health != "starting":
                    break
                time.sleep(1)
            print(f"HEALTHCHECK: {health}")
            if health != "healthy":
                failures.append("HEALTHCHECK")
        finally:
            subprocess.run(["docker", "stop", cid], capture_output=True)
    print("SMOKE OK" if not failures else f"SMOKE FAILED: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
