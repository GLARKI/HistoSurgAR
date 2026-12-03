#!/usr/bin/env python3
"""Build assets/brain.bin for HistoSurg AR.

Source mesh: FreeSurfer fsaverage6 pial surface (both hemispheres) with the
sulcal depth map, fetched through nilearn. An invented lesion (tumour with a
necrotic core and an infiltration zone that reaches beyond the visibly abnormal
tissue) is baked in as per-vertex values. Nothing here is patient data.

    ~/.venvs/hws2026/bin/python tools/build_brain.py [--fs-dir /tmp/hsar/fs]
"""
import argparse, json, struct
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

# Lesion definition, millimetres in fsaverage (RAS) space.
LESION_SEED_RAS = (-46.0, -2.0, 46.0)   # left hemisphere, lateral frontal convexity
R_TUMOUR = 21.0      # mean radius of the true tumour extent
R_VISIBLE = 13.5     # mean radius of the tissue that looks abnormal
R_NECROSIS = 6.5
MARGIN_BAND = 0.22   # |tumour - 0.5| below this counts as margin


def load(fs_dir):
    from nilearn import datasets, surface
    fs = datasets.fetch_surf_fsaverage("fsaverage6", data_dir=str(fs_dir))
    out = {}
    for h in ("left", "right"):
        mesh = surface.load_surf_mesh(fs[f"pial_{h}"])
        out[h] = (np.asarray(mesh.coordinates, np.float64), np.asarray(mesh.faces, np.int64),
                  np.asarray(surface.load_surf_data(fs[f"sulc_{h}"]), np.float64))
    return out


def vertex_normals(p, f):
    n = np.zeros_like(p)
    fn = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    for i in range(3):
        np.add.at(n, f[:, i], fn)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def smooth_noise(p, rng, scale, octaves=3):
    """Smooth pseudo-noise in [-1, 1] from a sum of random plane waves."""
    out = np.zeros(len(p))
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        for _ in range(7):
            k = rng.normal(size=3)
            k *= (2 * np.pi / scale) * (2 ** o) / np.linalg.norm(k)
            out += amp * np.sin(p @ k + rng.uniform(0, 2 * np.pi))
        tot += amp * np.sqrt(7 / 2)
        amp *= 0.5
    return np.clip(out / (tot * 1.4), -1, 1)


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -40, 40)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fs-dir", default="/tmp/hsar/fs")
    ap.add_argument("--out", default=str(ROOT / "assets" / "brain.bin"))
    a = ap.parse_args()

    d = load(a.fs_dir)
    pl, fl_, sl = d["left"]
    pr, fr_, sr = d["right"]
    assert np.array_equal(fl_, fr_), "hemispheres are expected to share the icosphere topology"
    n_h = len(pl)
    p = np.vstack([pl, pr])
    f = np.vstack([fl_, fr_ + n_h])
    sulc = np.concatenate([sl, sr])
    nrm = vertex_normals(p, f)
    # outward check
    c = p.mean(0)
    if np.mean(np.sum((p - c) * nrm, 1)) < 0:
        raise SystemExit("normals point inwards, flip the winding")

    rng = np.random.default_rng(11)
    left = np.arange(len(p)) < n_h
    seed = np.array(LESION_SEED_RAS)
    exposed = left & (sulc < np.percentile(sulc, 35))
    i0 = np.where(exposed)[0][np.argmin(np.linalg.norm(p[exposed] - seed, axis=1))]
    centre = p[i0].copy()
    dist = np.linalg.norm(p - centre, axis=1)

    n1 = smooth_noise(p, rng, 34.0)
    n2 = smooth_noise(p, rng, 22.0)
    n3 = smooth_noise(p, rng, 12.0, 2)
    r_t = R_TUMOUR * (1 + 0.30 * n1 + 0.10 * n3)
    r_v = R_VISIBLE * (1 + 0.22 * n2)
    r_v = np.minimum(r_v, r_t - 3.0)            # the visible part never reaches the true edge
    r_n = R_NECROSIS * (1 + 0.30 * n3)
    tumour = sigmoid((r_t - dist) / 1.5) * left
    visible = sigmoid((r_v - dist) / 2.2) * left
    necrosis = sigmoid((r_n - dist) / 0.9) * left

    # mild mass effect: the abnormal area bulges and its sulci flatten
    p2 = p + nrm * (2.6 * visible + 0.8 * tumour)[:, None]
    deep = np.clip(sulc, 0, None)
    p2 += nrm * (0.9 * deep * visible)[:, None]
    sulc2 = sulc * (1 - 0.55 * visible)

    margin = (np.abs(tumour - 0.5) < MARGIN_BAND) & (sulc < np.percentile(sulc, 58)) & left
    gap = (tumour > 0.5) & (visible < 0.5)

    # three.js axes: x right, y up, z towards the viewer  <-  RAS: x right, y anterior, z superior
    q = np.stack([p2[:, 0], p2[:, 2], -p2[:, 1]], 1)
    lo, hi = q.min(0), q.max(0)
    mid = (lo + hi) / 2
    q -= mid
    half = float(np.abs(q).max())
    pos = np.round(q / half * 32767).astype(np.int16)
    cen = np.array([centre[0], centre[2], -centre[1]]) - mid
    cn = np.array([nrm[i0, 0], nrm[i0, 2], -nrm[i0, 1]])

    s_lo, s_hi = np.percentile(sulc2, [0.5, 99.5])
    arrays = [
        ("pos", pos),
        ("faces", fl_.astype(np.uint16)),
        ("sulc", np.round(np.clip((sulc2 - s_lo) / (s_hi - s_lo), 0, 1) * 255).astype(np.uint8)),
        ("tumour", np.round(tumour * 255).astype(np.uint8)),
        ("visible", np.round(visible * 255).astype(np.uint8)),
        ("necrosis", np.round(necrosis * 255).astype(np.uint8)),
        ("margin", margin.astype(np.uint8)),
    ]
    header = {
        "units": "mm", "half": half, "verts": int(len(p)), "vertsPerHemi": int(n_h),
        "facesPerHemi": int(len(fl_)), "size": (hi - lo).round(2).tolist(),
        "lesion": {"centre": cen.round(3).tolist(), "normal": cn.round(4).tolist(),
                   "rTumour": R_TUMOUR, "rVisible": R_VISIBLE, "rNecrosis": R_NECROSIS},
        "arrays": [],
    }
    blob = b""
    for name, arr in arrays:
        raw = np.ascontiguousarray(arr).tobytes()
        header["arrays"].append({"name": name, "type": str(arr.dtype), "offset": len(blob),
                                 "length": int(arr.size)})
        blob += raw + b"\0" * (-len(raw) % 4)
    hj = json.dumps(header).encode()
    hj += b" " * (-len(hj) % 4)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_bytes(struct.pack("<I", len(hj)) + hj + blob)

    area = lambda m: float(m.sum()) / max(1, int((tumour > 0.5).sum()))
    print(f"wrote {a.out}: {(4 + len(hj) + len(blob)) / 1e6:.2f} MB, {len(p)} verts, {len(f)} faces")
    print(f"size mm {header['size']}, lesion centre {header['lesion']['centre']}")
    print(f"tumour verts {(tumour > 0.5).sum()}, visible {(visible > 0.5).sum()}, necrosis {(necrosis > 0.5).sum()}, "
          f"margin {margin.sum()}, tumour hidden beyond visible {area(gap):.0%}")


if __name__ == "__main__":
    main()
