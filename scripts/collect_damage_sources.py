#!/usr/bin/env python3
"""
Download and stage public infestation-damage image sources under
data/infestation_damage/_raw/.

Primary source: Figshare date-palm RGB/thermal set (DOI 10.6084/m9.figshare.25974295).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW = ROOT / "data" / "infestation_damage" / "_raw"
FIGSHARE_ARTICLE = 25974295
USER_AGENT = "yolov12_sosa-damage-collector/1.0"


def fetch_figshare_meta(article_id: int) -> dict:
    url = f"https://api.figshare.com/v2/articles/{article_id}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.load(resp)


def download_file(url: str, dest: Path, chunk: int = 1 << 20) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        print(f"Already present: {dest} ({dest.stat().st_size} bytes)")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    print(f"Downloading:\n  {url}\n  -> {dest}")
    with urllib.request.urlopen(req, timeout=600) as resp, open(tmp, "wb") as out:
        total = resp.headers.get("Content-Length")
        total_i = int(total) if total and total.isdigit() else None
        done = 0
        while True:
            buf = resp.read(chunk)
            if not buf:
                break
            out.write(buf)
            done += len(buf)
            if total_i:
                pct = 100.0 * done / total_i
                print(f"\r  {done / 1e6:.1f}/{total_i / 1e6:.1f} MB ({pct:.1f}%)", end="", flush=True)
            else:
                print(f"\r  {done / 1e6:.1f} MB", end="", flush=True)
    print()
    tmp.replace(dest)


def safe_extract(zip_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            # Zip-slip guard
            target = (out_dir / info.filename).resolve()
            if not str(target).startswith(str(out_dir.resolve())):
                raise RuntimeError(f"Blocked unsafe zip path: {info.filename}")
        print(f"Extracting {zip_path.name} -> {out_dir}")
        zf.extractall(out_dir)


def collect_figshare(raw_root: Path, skip_download: bool, force_extract: bool) -> Path:
    stage = raw_root / f"figshare_{FIGSHARE_ARTICLE}"
    stage.mkdir(parents=True, exist_ok=True)
    meta_path = stage / "figshare_meta.json"

    meta = fetch_figshare_meta(FIGSHARE_ARTICLE)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    files = meta.get("files") or []
    if not files:
        raise RuntimeError("Figshare article has no files")

    # Prefer the large dataset zip
    files_sorted = sorted(files, key=lambda f: int(f.get("size") or 0), reverse=True)
    f0 = files_sorted[0]
    zip_name = f0["name"]
    zip_path = stage / zip_name
    url = f0.get("download_url") or f"https://ndownloader.figshare.com/files/{f0['id']}"

    if not skip_download:
        download_file(url, zip_path)

    extract_dir = stage / "extracted"
    marker = extract_dir / ".extract_ok"
    if force_extract and extract_dir.exists():
        shutil.rmtree(extract_dir)
        marker = extract_dir / ".extract_ok"
    if not marker.exists():
        if not zip_path.is_file():
            raise FileNotFoundError(f"Missing zip: {zip_path}")
        safe_extract(zip_path, extract_dir)
        marker.write_text("ok\n", encoding="utf-8")
    else:
        print(f"Extract already done: {extract_dir}")

    print(f"Staged at: {stage}")
    return stage


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect public RPW damage image sources")
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=DEFAULT_RAW,
        help="Staging root (default: data/infestation_damage/_raw)",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Only extract if zip already present",
    )
    parser.add_argument(
        "--force-extract",
        action="store_true",
        help="Re-extract even if marker exists",
    )
    args = parser.parse_args()

    try:
        collect_figshare(args.raw_root.resolve(), args.skip_download, args.force_extract)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
    print("Done. See data/infestation_damage/SOURCES.md for licenses.")


if __name__ == "__main__":
    main()
