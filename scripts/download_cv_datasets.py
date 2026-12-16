"""Download the Route 3 road-hazard image datasets (free, no login).

    python scripts/download_cv_datasets.py            # both
    python scripts/download_cv_datasets.py rdd        # RDD2022 India only
    python scripts/download_cv_datasets.py speed      # speed-breaker set only

rdd    RDD2022/India.zip (527 MB, CC BY-SA 4.0). The India-only S3 link is dead, so the file is
       read out of the 13.3 GB figshare archive with HTTP range requests: only the bytes of
       India.zip are downloaded.
speed  Speed Breaker and Rumbler Detection dataset (248 MB, CC BY 4.0) from Hugging Face.

Files go to data/raw/cv/<name>/ (each in its own folder) and are not extracted here.
"""
import io
import struct
import sys
import urllib.error
import urllib.request
import zipfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "cv"
UA = {"User-Agent": "route-planning-coursework/1.0"}
RDD_URL = "https://ndownloader.figshare.com/files/38030910"
RDD_MEMBER = "RDD2022/India.zip"
SPEED_URL = ("https://huggingface.co/datasets/Aditya2302/speed-breaker-rumbler-dataset/"
             "resolve/main/dataset1.zip")
CHUNK = 8 << 20


def _get(url, start=None, end=None):
    h = dict(UA)
    if start is not None:
        h["Range"] = f"bytes={start}-{end}"
    return urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120)


class HttpFile(io.RawIOBase):
    """Seekable read-only view of a remote file (range requests); enough for zipfile."""

    def __init__(self, url):
        r = _get(url, 0, 0)
        self.url = r.geturl()  # resolve the redirect once (signed S3 URL)
        self.size = int(r.headers["Content-Range"].split("/")[1])
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        d = _get(self.url, self.pos, self.pos + n - 1).read()
        b[:len(d)] = d
        self.pos += len(d)
        return len(d)


def _progress(done, total, label):
    print(f"\r  {label}: {done / 1e6:7.1f} / {total / 1e6:.1f} MB ({100 * done / total:5.1f}%)",
          end="", flush=True)


def download_rdd() -> Path:
    dest_dir = OUT / "rdd2022_india"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / "India.zip"
    remote = HttpFile(RDD_URL)
    z = zipfile.ZipFile(io.BufferedReader(remote, 1 << 16))
    info = z.getinfo(RDD_MEMBER)
    if dest.exists() and dest.stat().st_size == info.file_size:
        print(f"  {dest.relative_to(ROOT)} already complete")
        return dest
    # local file header: 30 bytes + name + extra, then the member's data
    hdr = _get(remote.url, info.header_offset, info.header_offset + 29).read()
    name_len, extra_len = struct.unpack("<HH", hdr[26:30])
    start = info.header_offset + 30 + name_len + extra_len
    end = start + info.compress_size - 1
    print(f"  {RDD_MEMBER}: {info.compress_size / 1e6:.1f} MB "
          f"({'stored' if info.compress_type == 0 else 'deflated'}) at byte {start:,} "
          f"of the {remote.size / 1e9:.1f} GB archive")
    if info.compress_type != zipfile.ZIP_STORED:
        sys.exit("  India.zip is compressed inside the archive; resume logic expects it stored")
    part = dest.with_suffix(".part")
    done = part.stat().st_size if part.exists() else 0
    crc = 0
    if done:  # resume: re-checksum what we already have
        with open(part, "rb") as f:
            while b := f.read(CHUNK):
                crc = zlib.crc32(b, crc)
        print(f"  resuming at {done / 1e6:.1f} MB")
    url, fails = remote.url, 0
    with open(part, "ab") as f:
        while done < info.compress_size:
            pos = start + done
            try:
                data = _get(url, pos, min(pos + CHUNK - 1, end)).read()
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ConnectionError) as e:
                fails += 1
                if fails > 20:
                    raise
                url = _get(RDD_URL, 0, 0).geturl()  # signed S3 links expire: get a fresh one
                print(f"\n  ({e}; refreshed link, retry {fails})")
                continue
            fails = 0
            crc = zlib.crc32(data, crc)
            f.write(data)
            done += len(data)
            _progress(done, info.compress_size, "RDD2022 India")
    print()
    if crc & 0xFFFFFFFF != info.CRC:
        part.unlink()
        sys.exit("  CRC mismatch: download corrupted, run again")
    part.replace(dest)
    print(f"  CRC OK -> {dest.relative_to(ROOT)}")
    return dest


def download_speed() -> Path:
    dest_dir = OUT / "speed_breaker_hf"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / "dataset1.zip"
    r = _get(SPEED_URL)
    total = int(r.headers.get("Content-Length", 0))
    if dest.exists() and dest.stat().st_size == total:
        print(f"  {dest.relative_to(ROOT)} already complete")
        return dest
    part, done = dest.with_suffix(".part"), 0
    with open(part, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            _progress(done, total, "speed-breaker set")
    print()
    if total and done != total:
        sys.exit("  incomplete download, run again")
    with zipfile.ZipFile(part) as z:
        bad = z.testzip()
    if bad:
        sys.exit(f"  corrupt member {bad}, run again")
    part.replace(dest)
    print(f"  zip OK -> {dest.relative_to(ROOT)}")
    return dest


if __name__ == "__main__":
    which = sys.argv[1:] or ["rdd", "speed"]
    if "rdd" in which:
        download_rdd()
    if "speed" in which:
        download_speed()
