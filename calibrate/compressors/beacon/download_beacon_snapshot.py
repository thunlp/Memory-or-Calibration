#!/usr/bin/env python3
"""Chunked, resumable download of the Activation Beacon checkpoint.

Downloads from huggingface.co by default; set `HF_ENDPOINT` or pass
`--endpoint` to use a mirror.  Behind proxies that reset long single-stream
connections, or mirrors that throttle them, `huggingface_hub.snapshot_download`
can stall, so this fetches fixed-size byte ranges with curl, in parallel, and
resumes at chunk granularity.  It downloads `main`; the audits used commit
`1f8a0433` (see `results/reports/README.md`).

Usage:
    python download_beacon_snapshot.py \
        --dest "$MOC_ROOT"/compressors/beacon-qwen-2-7b-instruct \
        --workers 6
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO = "namespace-Pt/beacon-qwen-2-7b-instruct"
DEFAULT_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
SMALL_FILES = [
    ".gitattributes",
    "README.md",
    "added_tokens.json",
    "config.json",
    "configuration_qwen2.py",
    "generation_config.json",
    "infbench.json",
    "merges.txt",
    "model.safetensors.index.json",
    "modeling_beacon.py",
    "modeling_qwen2.py",
    "modeling_utils.py",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
]


def tree(endpoint: str) -> list[dict]:
    url = f"{endpoint}/api/models/{REPO}/tree/main"
    with urllib.request.urlopen(url, timeout=60) as handle:
        return json.load(handle)


def curl_range(url: str, start: int, end: int, out: Path, attempts: int = 8) -> None:
    expected = end - start + 1
    for attempt in range(1, attempts + 1):
        if out.is_file() and out.stat().st_size == expected:
            return
        cmd = [
            "curl",
            "-sS",
            "-L",
            "--http1.1",
            "-r",
            f"{start}-{end}",
            "--connect-timeout",
            "20",
            "--max-time",
            "1800",
            "--retry",
            "3",
            "--retry-delay",
            "2",
            "-o",
            str(out),
            url,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if out.is_file() and out.stat().st_size == expected:
            return
        if out.is_file():
            out.unlink()
        print(
            f"[retry {attempt}/{attempts}] {out.name} rc={proc.returncode} {proc.stderr.strip()[:200]}",
            flush=True,
        )
        time.sleep(min(30, 2 * attempt))
    raise RuntimeError(f"failed to fetch range {start}-{end} of {url}")


def download(url: str, dest: Path, size: int, chunk: int, workers: int) -> None:
    if dest.is_file() and dest.stat().st_size == size:
        print(f"skip {dest.name} ({size} bytes present)", flush=True)
        return
    parts_dir = dest.with_suffix(dest.suffix + ".parts")
    parts_dir.mkdir(parents=True, exist_ok=True)
    ranges = []
    for index, start in enumerate(range(0, size, chunk)):
        end = min(start + chunk - 1, size - 1)
        ranges.append((index, start, end, parts_dir / f"{index:05d}.part"))
    todo = [item for item in ranges if not (item[3].is_file() and item[3].stat().st_size == item[2] - item[1] + 1)]
    print(f"{dest.name}: {len(ranges)} chunks, {len(todo)} to fetch, workers={workers}", flush=True)
    started = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(curl_range, url, start, end, path): (index, start, end)
            for index, start, end, path in todo
        }
        for future in as_completed(futures):
            future.result()
            done += 1
            if done % 4 == 0 or done == len(todo):
                elapsed = max(1e-6, time.time() - started)
                print(
                    f"  {dest.name}: {done}/{len(todo)} fetched "
                    f"({elapsed:.0f}s, {done * chunk / elapsed / 1e6:.2f} MB/s)",
                    flush=True,
                )
    tmp = dest.with_suffix(dest.suffix + ".assembling")
    with tmp.open("wb") as handle:
        for index, start, end, path in ranges:
            data = path.read_bytes()
            if len(data) != end - start + 1:
                raise RuntimeError(f"chunk {path} has {len(data)} bytes, expected {end - start + 1}")
            handle.write(data)
    if tmp.stat().st_size != size:
        raise RuntimeError(f"{tmp} has {tmp.stat().st_size} bytes, expected {size}")
    tmp.replace(dest)
    for _, _, _, path in ranges:
        if path.is_file():
            path.unlink()
    try:
        parts_dir.rmdir()
    except OSError:
        pass
    print(f"assembled {dest} ({size} bytes)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", required=True, type=Path)
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    # The mirror throttles per connection (~0.25 MB/s); aggregate scales to
    # ~13 MB/s at 20 workers, so keep the parallelism high.
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--chunk-mb", type=int, default=32)
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    entries = {item["path"]: item.get("size") for item in tree(args.endpoint)}
    missing = [name for name in SMALL_FILES if name not in entries]
    if missing:
        raise SystemExit(f"repo tree is missing {missing}")
    for name in SMALL_FILES:
        dest = args.dest / name
        size = entries[name]
        if dest.is_file() and (size is None or dest.stat().st_size == size):
            continue
        url = f"{args.endpoint}/{REPO}/resolve/main/{name}"
        subprocess.run(["curl", "-sS", "-L", "--http1.1", "--retry", "5", "-o", str(dest), url], check=True)
        if size is not None and dest.stat().st_size != size:
            raise RuntimeError(f"{dest} has {dest.stat().st_size} bytes, expected {size}")
    shards = sorted(name for name in entries if name.endswith(".safetensors"))
    print(f"shards: {shards}", flush=True)
    for name in shards:
        size = entries[name]
        if size is None:
            raise SystemExit(f"no size for {name}")
        url = f"{args.endpoint}/{REPO}/resolve/main/{name}"
        download(url, args.dest / name, int(size), args.chunk_mb * 1024 * 1024, args.workers)
    print("DONE", args.dest, flush=True)


if __name__ == "__main__":
    sys.exit(main())
