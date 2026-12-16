"""Fetch the Indian photos of the EDK Global Potholes Dataset (CC-BY-4.0, Hugging Face).

    python scripts/download_edk_potholes.py [--regions India]

EDK-Earth/global-potholes-dataset: 29,261 Mapillary street photos that EDK's model flagged as
containing a pothole, each with latitude / longitude (image-level labels, no boxes). The image zip
is 1.28 GB; only the members of the chosen regions are read, with HTTP range requests.

Output: data/raw/edk_potholes/images/<id>.jpg and data/raw/edk_potholes/selected.csv
Attribution: EDK (edk.earth), imagery from Mapillary contributors, CC-BY-4.0.
"""
import argparse
import csv
import io
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor
import sys
import urllib.error
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_cv_datasets import HttpFile, _get  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "edk_potholes"
BASE = "https://huggingface.co/datasets/EDK-Earth/global-potholes-dataset/resolve/main/"
BLR = (12.73, 13.18, 77.37, 77.85)


class RetryHttpFile(HttpFile):
    """Re-resolve the signed download URL when it expires (403) and continue."""

    def __init__(self, url):
        self.origin = url
        super().__init__(url)

    def readinto(self, b):
        for _ in range(3):
            try:
                return super().readinto(b)
            except urllib.error.HTTPError as e:
                if e.code not in (403, 410):
                    raise
                HttpFile.__init__(self, self.origin)
        return super().readinto(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regions", nargs="+", default=["India"])
    a = ap.parse_args()
    (OUT / "images").mkdir(parents=True, exist_ok=True)
    csv_path = OUT / "Global_Potholes_Dataset.csv"
    if not csv_path.exists():
        import urllib.request
        urllib.request.urlretrieve(BASE + "Global_Potholes_Dataset.csv", csv_path)
    rows = [r for r in csv.DictReader(open(csv_path, encoding="utf-8")) if r["region"] in a.regions]
    for r in rows:
        lat, lon = float(r["latitude"]), float(r["longitude"])
        r["bengaluru"] = int(BLR[0] < lat < BLR[1] and BLR[2] < lon < BLR[3])
    with open(OUT / "selected.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    want = {r["filename"] for r in rows}
    zf = zipfile.ZipFile(io.BufferedReader(RetryHttpFile(BASE + "Global_Potholes_Dataset-image.zip"),
                                           buffer_size=96 << 10))
    members = [m for m in zf.infolist() if Path(m.filename).name in want]
    print(f"{len(rows)} photos in {a.regions}; {len(members)} found in the zip "
          f"({sum(m.compress_size for m in members) / 1e6:.0f} MB)")
    todo = [m for m in members if not ((OUT / "images" / Path(m.filename).name).exists()
                                       and (OUT / "images" / Path(m.filename).name).stat().st_size == m.file_size)]
    url = RetryHttpFile(BASE + "Global_Potholes_Dataset-image.zip").url

    def fetch(m):
        """One range request per member: local header (30 B + name + extra) + compressed data."""
        for attempt in range(4):
            try:
                end = m.header_offset + 30 + len(m.filename.encode()) + 1024 + m.compress_size
                raw = _get(url, m.header_offset, end).read()
                n, e = struct.unpack("<HH", raw[26:30])
                data = raw[30 + n + e: 30 + n + e + m.compress_size]
                if m.compress_type == zipfile.ZIP_DEFLATED:
                    data = zlib.decompress(data, -15)
                if zlib.crc32(data) != m.CRC:
                    raise ValueError("CRC mismatch")
                (OUT / "images" / Path(m.filename).name).write_bytes(data)
                return True
            except Exception:  # noqa: BLE001 - retry, then give up on this photo
                if attempt == 3:
                    return False
        return False

    ok = 0
    with ThreadPoolExecutor(16) as ex:
        for i, r in enumerate(ex.map(fetch, todo), 1):
            ok += r
            if i % 100 == 0:
                print(f"  {i}/{len(todo)}", flush=True)
    print(f"done: {ok}/{len(todo)} new images in {OUT / 'images'} "
          f"({len(members) - len(todo)} were already there)")


if __name__ == "__main__":
    main()
