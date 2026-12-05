"""Download the pinned MediaMTX release (used only for the simulated camera) and verify its SHA-256.

Usage:  python tools/get_mediamtx.py
Result: tools/mediamtx/mediamtx.exe  (config: tools/mediamtx/cowcare_sim.yml, kept in the project)
"""
import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

VERSION = "v1.21.3"   # pinned; released 2026-10-25
ASSET = f"mediamtx_{VERSION}_windows_amd64.zip"
BASE = f"https://github.com/bluenviron/mediamtx/releases/download/{VERSION}"
DEST = Path(__file__).resolve().parent / "mediamtx"


def main():
    DEST.mkdir(exist_ok=True)
    sums = urllib.request.urlopen(f"{BASE}/checksums.sha256", timeout=60).read().decode()
    expected = next(line.split()[0] for line in sums.splitlines() if line.strip().endswith(ASSET))
    data = urllib.request.urlopen(f"{BASE}/{ASSET}", timeout=300).read()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise SystemExit(f"checksum mismatch: expected {expected}, got {actual} - not extracting")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for name in ("mediamtx.exe", "LICENSE"):
            (DEST / name).write_bytes(z.read(name))
    print(f"MediaMTX {VERSION} installed in {DEST} (sha256 OK)")


if __name__ == "__main__":
    main()
