"""Measure mapped startup, resident memory, and screening over loopback HTTP."""

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path
from time import perf_counter, sleep
from urllib.request import Request, urlopen

READY = re.compile(r"^moloverlay listening on http://127\.0\.0\.1:(\d+)$", re.MULTILINE)
ROOT = Path(__file__).resolve().parents[1]


def _request(port: int, path: str, timeout: int, body: bytes | None = None) -> bytes:
    headers = {"Content-Type": "application/json"} if body is not None else {}
    request = Request(f"http://127.0.0.1:{port}{path}", data=body, headers=headers)
    with urlopen(request, timeout=timeout) as response:
        return response.read()


def _rss_kib(pid: int) -> int:
    return int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)]))


def _wait_for_port(process: subprocess.Popen, server_log: Path, deadline: float) -> int:
    while perf_counter() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"moloverlay serve exited with status {process.returncode}")
        match = READY.search(server_log.read_text(encoding="utf-8", errors="replace"))
        if match:
            return int(match[1])
        sleep(0.01)
    raise RuntimeError("timed out waiting for moloverlay serve to listen")


def _measure(archive: Path, body: bytes, repeats: int, timeout: int) -> dict:
    archive_bytes = archive.stat().st_size
    command = [sys.executable, "-m", "moloverlay._cli", "serve", str(archive), "--port", "0"]
    with tempfile.TemporaryDirectory() as temp:
        server_log = Path(temp) / "server.log"
        with server_log.open("wb") as log:
            started = perf_counter()
            process = subprocess.Popen(command, stderr=log)
        try:
            port = _wait_for_port(process, server_log, started + timeout)
            startup_ms = (perf_counter() - started) * 1000
            rss_ready_kib = _rss_kib(process.pid)
            health = json.loads(_request(port, "/health", timeout))
            samples = []
            for _ in range(repeats + 1):
                before = perf_counter()
                response = _request(port, "/screen", timeout, body)
                samples.append((perf_counter() - before) * 1000)
                hit_count = len(json.loads(response)["hits"])
            return {
                "archive": archive.name,
                "archive_bytes": archive_bytes,
                "conformers": health["conformers"],
                "startup_ms": startup_ms,
                "rss_ready_kib": rss_ready_kib,
                "rss_after_requests_kib": _rss_kib(process.pid),
                "first_request_ms": samples[0],
                "warm_requests_ms": samples[1:],
                "hits": hit_count,
            }
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            detail = server_log.read_text(encoding="utf-8", errors="replace").strip()
            raise RuntimeError(f"{archive}: {exc}\n{detail}".rstrip()) from exc
        finally:
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", type=Path, help="3D SDF query used for every archive")
    parser.add_argument("archives", nargs="+", type=Path, help="one prepared .shapes file per run")
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=5, help="warm requests after the first request")
    parser.add_argument("--timeout", type=int, default=120, help="seconds per startup or HTTP request")
    parser.add_argument("--transforms", action="store_true", help="include final hit transforms in JSON")
    args = parser.parse_args()
    if not 1 <= args.top_k <= 1000 or min(args.repeats, args.timeout) < 1:
        parser.error("top-k must be in [1, 1000] and repeats and timeout must be positive")

    try:
        sdf = args.query.read_bytes()
        body = json.dumps({"sdf": sdf.decode("utf-8"), "top_k": args.top_k,
                           "transforms": args.transforms}).encode("utf-8")
        report = {
            "date": date.today().isoformat(),
            "versions": {"moloverlay": subprocess.check_output(
                ["git", "describe", "--always", "--dirty"], cwd=ROOT, text=True,
            ).strip(), "python": platform.python_version()},
            "machine": {"chip": subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True,
            ).strip(), "macos": platform.mac_ver()[0], "loadavg_start": os.getloadavg()},
            "query": args.query.name,
            "query_sha256": hashlib.sha256(sdf).hexdigest(),
            "request": {"top_k": args.top_k, "transforms": args.transforms, "warm_repeats": args.repeats},
            "libraries": [_measure(path, body, args.repeats, args.timeout) for path in args.archives],
        }
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
