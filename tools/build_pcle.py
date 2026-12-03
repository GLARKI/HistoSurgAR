#!/usr/bin/env python3
"""Build the pCLE sprite sheets for HistoSurg AR from the public pCLE Regression Dataset.

Source: Xu C, Roddan A, Davids J, Weld A, Xu H, Giannarou S. pCLE Regression Dataset.
Zenodo 2022, https://zenodo.org/records/7147878 (CC BY 4.0). Ex-vivo pig brain,
Cellvizio Z 1800 miniprobe, one frame per 5 um of probe distance.

Only the frames that are needed are read from the 4.4 GB archive, through HTTP
range requests. The frames are stored as pickles; they are loaded with an
unpickler that accepts numpy arrays and nothing else.

All three videos show healthy white matter. Which video stands for which class
in the demo is a choice made for looks, not a label from the dataset.

    ~/.venvs/hws2026/bin/python tools/build_pcle.py [--cache /tmp/hsar/prd]
"""
import argparse, io, json, os, pickle, time, urllib.request, zipfile
from pathlib import Path
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parent.parent
RECORD = "https://zenodo.org/api/records/7147878/files/"
VIDEOS = {"healthy": "0020", "tumour": "0060", "necrosis": "0016"}   # stand-ins, see above
LEVELS = [0, 20, 40, 60, 80, 110, 150, 200, 260, 320]                # probe distance, um
TILE = (320, 228)

ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
           ("numpy", "ndarray"), ("numpy", "dtype")}


class ArraysOnly(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked {module}.{name}")


class HttpFile(io.RawIOBase):
    """Seekable read-only view of a remote file, fetched in 1 MB blocks."""
    def __init__(self, url, block=1 << 20):
        self.url, self.block, self.pos, self.cache = url, block, 0, {}
        with self._open(0, 0) as r:
            self.size = int(r.headers["Content-Range"].split("/")[1])
    def _open(self, a, b):
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={a}-{b}", "User-Agent": "range-reader"})
        return urllib.request.urlopen(req, timeout=120)
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos
    def _get(self, a, b):
        for attempt in range(6):
            try:
                with self._open(a, b) as r:
                    return r.read()
            except Exception as e:                      # rate limit or a dropped connection
                time.sleep(5 * (attempt + 1))
        raise IOError("range request failed")
    def readinto(self, buf):
        n = min(len(buf), self.size - self.pos)
        if n <= 0: return 0
        first, last = self.pos // self.block, (self.pos + n - 1) // self.block
        missing = [i for i in range(first, last + 1) if i not in self.cache]
        if missing:
            data = self._get(missing[0] * self.block, min((missing[-1] + 1) * self.block, self.size) - 1)
            for i in range(missing[0], missing[-1] + 1):
                self.cache[i] = data[(i - missing[0]) * self.block:(i - missing[0] + 1) * self.block]
        chunk = b"".join(self.cache[i] for i in range(first, last + 1))
        s = self.pos - first * self.block
        buf[:n] = chunk[s:s + n]
        self.pos += n
        for k in list(self.cache)[:-16] if len(self.cache) > 64 else []:
            del self.cache[k]
        return n


def fetch(cache):
    series = cache / "series"
    series.mkdir(parents=True, exist_ok=True)
    need = [(v, L) for v in VIDEOS.values() for L in LEVELS if not (series / f"{v}_d{L:03d}.npy").exists()]
    if not need:
        return series
    index = {}
    for name in ("test_dataset.json", "train_dataset.json"):
        fp = cache / name
        if not fp.exists():
            urllib.request.urlretrieve(RECORD + name + "/content", fp)
        for e in json.loads(fp.read_text()).values():
            index[(os.path.basename(e["video_mkt"])[-8:-4], int(e["distance"]))] = (
                os.path.basename(e["video_mkt"]), os.path.basename(e["frame"]))
    z = zipfile.ZipFile(io.BufferedReader(HttpFile(RECORD + "PRD_dataset.zip/content"), buffer_size=1 << 20))
    for v, L in need:
        video, frame = index[(v, L)]
        arr = ArraysOnly(io.BytesIO(z.read(f"targetFiles_250521/{video}/{frame}"))).load()
        np.save(series / f"{v}_d{L:03d}.npy", arr.astype(np.float32))
        print("fetched", v, L)
    return series


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="/tmp/hsar/prd")
    a = ap.parse_args()
    series = fetch(Path(a.cache))
    for cls, v in VIDEOS.items():
        ref = np.load(series / f"{v}_d000.npy")
        lo, hi = np.percentile(ref, [1, 99.7])
        tiles = []
        for L in LEVELS:
            f = np.load(series / f"{v}_d{L:03d}.npy")
            im = np.clip((f - lo) / (hi - lo), 0, 1) ** 0.85      # one gain per video: far frames stay dim
            tiles.append(cv2.resize((im * 255).astype(np.uint8), TILE, interpolation=cv2.INTER_AREA))
        cv2.imwrite(str(ROOT / "assets" / f"pcle_{cls}.jpg"), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 82])
    meta = {"levels": LEVELS, "tile": list(TILE), "videos": VIDEOS}
    (ROOT / "js" / "pcle-meta.js").write_text(
        "// Generated by tools/build_pcle.py\nexport const PCLE = " + json.dumps(meta) + ";\n")
    print("wrote pcle sprites", [os.path.getsize(ROOT / "assets" / f"pcle_{c}.jpg") // 1024 for c in VIDEOS], "KB")


if __name__ == "__main__":
    main()
