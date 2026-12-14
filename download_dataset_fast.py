"""Multi-connection resume download for large files (Zenodo etc.)."""
from __future__ import annotations

import os
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

requests.packages.urllib3.disable_warnings()

URL = "https://zenodo.org/records/18735961/files/Dataset_MatterChat.zip"
OUT = r"F:\cursor_project\cursor_project\Matterchat\Dataset_MatterChat.zip"
WORKERS = 8
CHUNK = 8 * 1024 * 1024  # 8 MB per request chunk while writing
PART_SIZE = 64 * 1024 * 1024  # 64 MB per parallel part
MAX_RETRIES = 12
PRINT_LOCK = threading.Lock()


def log(msg: str) -> None:
    with PRINT_LOCK:
        print(msg, flush=True)


def head_size(url: str) -> int:
    # Prefer Range probe: some CDNs mishandle HEAD
    r = requests.get(url, headers={"Range": "bytes=0-0"}, verify=False, timeout=60, stream=True)
    r.raise_for_status()
    cr = r.headers.get("Content-Range", "")
    r.close()
    if "/" in cr:
        return int(cr.split("/")[-1])
    r2 = requests.head(url, allow_redirects=True, verify=False, timeout=60)
    length = r2.headers.get("Content-Length")
    if not length:
        raise RuntimeError("Cannot determine remote file size")
    return int(length)


def download_part(url: str, path: str, start: int, end: int, part_id: int) -> int:
    """Download inclusive byte range [start, end] into path at offset start."""
    expected = end - start + 1
    # skip if already filled
    if os.path.exists(path) and os.path.getsize(path) > end:
        # verify local segment not empty? we assume sparse/preallocated fill
        pass

    attempt = 0
    while attempt < MAX_RETRIES:
        attempt += 1
        try:
            # if partial within this part already written, resume inside part
            # We track per-part temp files for simplicity
            part_path = f"{path}.part{part_id:04d}"
            have = os.path.getsize(part_path) if os.path.exists(part_path) else 0
            if have >= expected:
                return expected
            cur = start + have
            headers = {"Range": f"bytes={cur}-{end}"}
            with requests.get(
                url,
                headers=headers,
                stream=True,
                verify=False,
                timeout=(30, 300),
                allow_redirects=True,
            ) as r:
                if r.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {r.status_code} for part {part_id}")
                mode = "ab" if have else "wb"
                with open(part_path, mode) as f:
                    for chunk in r.iter_content(CHUNK):
                        if chunk:
                            f.write(chunk)
            size = os.path.getsize(part_path)
            if size >= expected:
                log(f"  part {part_id:04d} done ({size / 1e6:.1f} MB)")
                return size
            log(f"  part {part_id:04d} incomplete {size}/{expected}, retry {attempt}")
        except Exception as e:
            log(f"  part {part_id:04d} error: {e} (retry {attempt})")
            time.sleep(min(2 * attempt, 20))
    raise RuntimeError(f"part {part_id} failed")


def merge_parts(path: str, n_parts: int, total: int) -> None:
    log("Merging parts...")
    with open(path, "wb") as out:
        for i in range(n_parts):
            part_path = f"{path}.part{i:04d}"
            with open(part_path, "rb") as inp:
                while True:
                    buf = inp.read(CHUNK)
                    if not buf:
                        break
                    out.write(buf)
            os.remove(part_path)
    final = os.path.getsize(path)
    if final != total:
        raise RuntimeError(f"Merged size {final} != expected {total}")
    log(f"OK: {path} ({final / 1e9:.2f} GB)")


def main() -> None:
    url = URL
    path = OUT
    workers = WORKERS

    total = head_size(url)
    log(f"Remote size: {total / 1e9:.2f} GB")
    log(f"Output: {path}")
    log(f"Workers: {workers}, part size: {PART_SIZE / 1e6:.0f} MB")

    # If single partial file from curl exists and no .part* yet, keep using curl resume
    # by converting remaining into parts starting after existing bytes.
    existing = os.path.getsize(path) if os.path.exists(path) else 0
    parts_exist = any(
        os.path.exists(f"{path}.part{i:04d}") for i in range(0, 1)
    )

    if existing and existing < total and not any(
        os.path.exists(f"{path}.part{i:04d}") for i in range(256)
    ):
        log(f"Found curl partial file: {existing / 1e9:.2f} GB — will download remainder in parts")
        # Move existing bytes into part0000 conceptually by keeping file and only
        # downloading [existing, total). We'll write remainder parts then concat.
        # Simpler approach: rename existing to .part_head and download rest in parts.
        head_path = path + ".head"
        if not os.path.exists(head_path):
            os.replace(path, head_path)
        else:
            # prefer larger
            if existing > os.path.getsize(head_path):
                os.replace(path, head_path)
            elif os.path.exists(path):
                os.remove(path)
        start0 = os.path.getsize(head_path)
    else:
        head_path = None
        start0 = 0
        if existing >= total:
            log("Already complete.")
            return

    ranges = []
    pos = start0
    part_id = 0
    while pos < total:
        end = min(pos + PART_SIZE - 1, total - 1)
        ranges.append((part_id, pos, end))
        pos = end + 1
        part_id += 1

    log(f"Parts to fetch: {len(ranges)} (starting at byte {start0})")

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [
            ex.submit(download_part, url, path, start, end, pid)
            for pid, start, end in ranges
        ]
        for fut in as_completed(futs):
            fut.result()

    # Merge: optional head + parts
    log("Assembling final file...")
    with open(path, "wb") as out:
        if head_path and os.path.exists(head_path):
            log(f"  writing head {os.path.getsize(head_path) / 1e9:.2f} GB")
            with open(head_path, "rb") as inp:
                while True:
                    buf = inp.read(CHUNK)
                    if not buf:
                        break
                    out.write(buf)
        for pid, start, end in ranges:
            part_path = f"{path}.part{pid:04d}"
            with open(part_path, "rb") as inp:
                while True:
                    buf = inp.read(CHUNK)
                    if not buf:
                        break
                    out.write(buf)
            os.remove(part_path)
    if head_path and os.path.exists(head_path):
        os.remove(head_path)

    final = os.path.getsize(path)
    log(f"DONE: {final / 1e9:.2f} GB (expected {total / 1e9:.2f} GB)")
    if final != total:
        sys.exit(1)


if __name__ == "__main__":
    main()
