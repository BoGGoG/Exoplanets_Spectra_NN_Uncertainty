"""Fixed test sets from the stored nine-gas spectra (slice 018, step 8, sets A-C). numpy only, no PLATON import.

Every set uses the same planets (the database's test set), so differences between sets come from the bins alone.
- A ``random_snapped``: one ``mixed_layout`` per planet (the training recipe), edges moved to the stored edges (``loader.snap``), as in training.
- B ``random_exact``: the same layouts before moving the edges, binned exactly (``store.rebin`` splits stored cells by the fraction in the bin).
- C ``<instrument>``: fixed bins of real instruments (``binning/instruments.py``), resolving power capped at ``R_CAP``; Ariel's 52 bins as they are.
  Several instruments in one set = their bins together (overlaps kept, as in real combined spectra).

Noise (Marco, 2026-12-22): level L (ppm) = sigma of a bin with R = 100, and sigma = L * sqrt(R_bin / 100) with R_bin = centre / width (photon noise,
same photons per ln lambda everywhere); y = y_clean + sigma * z, z standard normal, drawn once per set and stored. The levels share z (y differs
only by the scale of the noise); A and B share z (their difference is the binning alone). The network gets (lo, hi, y, sigma).

Storage: ragged (``n`` bins of each spectrum; flat arrays of all bins), ``data.npz`` + ``meta.json`` per set. ``read`` gives padded arrays."""

from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np

from ..binning import instruments
from ..binning.layouts import mixed_layout
from . import loader, store

LEVELS_PPM = (10.0, 30.0, 100.0)
R_CAP = 300.0
LAYOUT_SEED, NOISE_SEED = 8018, 9018
COMBINED = {"soss_g395h_lrs": ("niriss_soss_o2", "niriss_soss_o1", "nirspec_g395h", "miri_lrs")}   # Marco 2026-12-22
SINGLE = {"niriss_soss": ("niriss_soss_o2", "niriss_soss_o1")}                                    # SOSS orders 1 + 2 together
PLANET_KEYS = ("theta", "rp", "mp", "rs")


def sigma(lo, hi, level_ppm):
    """Error bar of each bin (fraction): level_ppm for a bin of R = 100, times sqrt(R_bin / 100)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return level_ppm * 1e-6 * np.sqrt((lo + hi) / 2 / (hi - lo) / 100)


def instrument_sets():
    """{set name: instrument names}: every instrument of ``instruments.NAMES`` alone (SOSS orders together), plus the combined sets."""
    out = {}
    for name in instruments.NAMES:
        key = next((k for k, v in SINGLE.items() if name in v), name)
        out[key] = SINGLE.get(key, (name,))
    return out | COMBINED


def instrument_bins(names, r_cap=R_CAP):
    """(lo, hi) of the instruments together, sorted by lo. Ariel is never capped."""
    parts = [instruments.layout(n, None if n == "ariel" else r_cap) for n in names]
    lo, hi = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    o = np.argsort(lo, kind="stable")
    return lo[o], hi[o]


def random_layouts(n, seed=LAYOUT_SEED, **kw):
    """n layouts of ``mixed_layout`` (training defaults unless ``kw``); planet i uses its own generator (seed, i), so subsets are reproducible."""
    return [mixed_layout(np.random.default_rng([seed, i]), **kw) for i in range(n)]


def snapped(edges, layouts):
    """The layouts with their edges moved to the nearest stored edge, as the training loader does."""
    out = []
    for lo, hi in layouts:
        ia, ib = loader.snap(edges, lo, hi)
        out.append((edges[ia], edges[ib]))
    return out


def bin_each(edges, depth, layouts, rows=None):
    """Exact averages (float64) of spectra ``depth`` [N, M] (float, or packed (uint16, offset, step)) over each planet's own layout."""
    rows = range(len(layouts)) if rows is None else rows
    out = []
    for r, (lo, hi) in zip(rows, layouts):
        v = depth[r] if not isinstance(depth, tuple) else store.unpack(depth[0][r:r + 1], depth[1][r:r + 1], depth[2][r:r + 1])[0]
        out.append(store.rebin(edges, np.asarray(v, float)[None], lo, hi)[0])
    return out


def bin_fixed(edges, depth, lo, hi, chunk=500):
    """Exact averages (float64) of all spectra over one layout, in chunks (packed or float input as in ``bin_each``)."""
    n = len(depth[0]) if isinstance(depth, tuple) else len(depth)
    out = []
    for a in range(0, n, chunk):
        v = store.unpack(*(x[a:a + chunk] for x in depth)) if isinstance(depth, tuple) else depth[a:a + chunk]
        out.append(store.rebin(edges, np.asarray(v, float), lo, hi))
    return np.concatenate(out)


def noise_z(name, sizes, seed=NOISE_SEED):
    """Standard normal draws for every bin of a set (flat), from a generator of (seed, crc32(name))."""
    return np.random.default_rng([seed, zlib.crc32(name.encode())]).standard_normal(int(np.sum(sizes)))


def write(out, name, planets, index, lo, hi, y_clean, z, meta, levels=LEVELS_PPM):
    """One set: ``lo``, ``hi``, ``y_clean`` lists of per-spectrum arrays; ``z`` flat; ``planets`` dict of per-planet arrays (rows ``index``)."""
    out = Path(out) / name
    out.mkdir(parents=True, exist_ok=True)
    n = np.array([len(a) for a in lo], np.int32)
    flat = dict(lo=np.concatenate(lo), hi=np.concatenate(hi), y_clean=np.concatenate(y_clean))
    if len(z) != len(flat["lo"]):
        raise ValueError("z must have one value per bin")
    arrays = dict(n=n, index=np.asarray(index), z=z, **flat, **{k: np.asarray(planets[k])[index] for k in PLANET_KEYS})
    for level in levels:
        s = sigma(flat["lo"], flat["hi"], level)
        arrays[f"sigma_{level:g}"], arrays[f"y_{level:g}"] = s, flat["y_clean"] + s * z
    np.savez(out / "data.npz", **arrays)
    (out / "meta.json").write_text(json.dumps(meta | dict(name=name, n_spectra=len(n), n_bins=int(n.sum()), levels_ppm=list(levels)), indent=1))
    return out


def read(path, level=None, pad=True):
    """(dict, meta) of a set. With ``level`` (ppm): ``y`` and ``sigma`` of that level. ``pad``: arrays [N, max n] + ``mask`` instead of flat."""
    path = Path(path)
    meta = json.loads((path / "meta.json").read_text())
    with np.load(path / "data.npz") as z:
        d = {k: z[k] for k in z.files}
    if level is not None:
        d["y"], d["sigma"] = d[f"y_{level:g}"], d[f"sigma_{level:g}"]
    if not pad:
        return d, meta
    n = d["n"]
    mask = np.arange(n.max())[None] < n[:, None]
    flat = [k for k in d if k not in ("n", "index", *PLANET_KEYS)]
    for k in flat:
        p = np.zeros(mask.shape, d[k].dtype)
        p[mask] = d[k]
        d[k] = p
    d["mask"] = mask
    return d, meta
