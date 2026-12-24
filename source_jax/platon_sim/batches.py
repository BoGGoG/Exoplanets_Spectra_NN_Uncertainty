"""Spectra for the training on the nine-gas database (slice 019): layouts, noise, and the split of a step into micro-batches. numpy, no PLATON import.

Order (R8): a step first draws its spectra independently of each other (planet, layout from the pool, noise); the length of a layout plays no role.
Only then they are sorted into length classes and split into micro-batches that fit into memory. Every spectrum is used once with weight 1 / (spectra
per step); the trainer sums the weighted losses, it never averages per micro-batch. A partly filled micro-batch is filled up with *copies of its
first spectrum* (mask and target too) of weight 0: a fully masked row would give NaN in the signed normalization, also with weight 0.

Everything of step s comes from the generator (seed, stream, s), so a resumed run gets the same batches without any saved state.

Noise (Marco, 2026-12-23): sigma = L sqrt(R_bin / 100) * curve(lambda) * scatter, y = depth + sigma * normal. L log-uniform. Curve and scatter only for a random
part ``p_shaped`` of the spectra: curve = exp(Legendre polynomials 1-4 in ln lambda, coefficient sd uniform in (0, curve_sd), width-weighted mean 0
over the bins, clipped at a factor curve_clip); scatter = log-normal per bin, size log-uniform in scatter_dex."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from ..binning.layouts import mixed_layout
from . import generate, loader, testsets

STEP_STREAM, LAYOUT_STREAM = 1, 2                 # second number of the seeds of a run


@dataclass(frozen=True)
class NoiseConfig:
    level_ppm: tuple = (5.0, 500.0)               # sigma of a bin with R = 100, log-uniform
    p_shaped: float = 0.5
    curve_sd: float = 1.0
    curve_clip: float = 10.0
    scatter_dex: tuple = (0.02, 0.15)
    lam_range: tuple = (0.2, 29.01)               # um, range of the Legendre variable

    def __post_init__(self):
        for k in ("level_ppm", "scatter_dex", "lam_range"):
            object.__setattr__(self, k, tuple(float(v) for v in getattr(self, k)))


@dataclass
class Database:
    """Packed spectra in RAM. theta in physical units, columns ``names``; low, high = prior limits (all uniform)."""
    packed: np.ndarray
    offset: np.ndarray
    step: np.ndarray
    theta: np.ndarray
    edges: np.ndarray
    names: tuple
    low: np.ndarray
    high: np.ndarray
    info: dict                                    # what defines the data: config with seed, PLATON commit

    @classmethod
    def load(cls, path, n=None):
        """The first n spectra (default all) of a data set written by ``generate``. Only the shards needed are read."""
        d, meta = generate.load(path, unpack=False) if n is None else _load_first(Path(path), n)
        c = meta["config"]
        lim = np.array([c["planet_ranges"]["T"], *c["log_x"].values()], float)
        names = tuple(meta["param_names"])
        if names != ("T", *(f"log_{g}" for g in c["log_x"])):
            raise ValueError(f"unexpected parameter names {names}")
        return cls(d["depth"], d["offset"], d["step"], d["theta"], np.array(meta["edges_um"]), names, lim[:, 0], lim[:, 1],
                   dict(config=c, platon_commit=meta["platon_commit"], n=len(d["theta"])))

    def z(self, rows):
        """Targets in prior-sd units."""
        return ((self.theta[rows] - self.low) / (self.high - self.low) - 0.5) * np.sqrt(12.0)


def _load_first(path, n):
    """The first n spectra. The arrays are allocated once and filled shard by shard: peak memory = the result plus one shard."""
    import json
    meta = json.loads((path / "meta.json").read_text())
    files, sizes = sorted(path.glob("shard_*.npz")), []
    for f in files:                               # sizes from the headers, before anything is allocated
        if sum(sizes) >= n:
            break
        head = generate._headers(f)
        sizes.append(head["theta"][0][0])
    if sum(sizes) < n:
        raise ValueError(f"{path} has only {sum(sizes)} spectra, {n} wanted")
    d = {k: np.empty((n, *head[k][0][1:]), head[k][1]) for k in ("depth", "offset", "step", "theta")}
    start = 0
    for f, size in zip(files, sizes):             # without strict: files after the last one needed are not opened
        take = min(size, n - start)
        with np.load(f) as s:
            for k in d:
                d[k][start:start + take] = s[k][:take]
        start += take
    return d, meta


@dataclass
class Layouts:
    """Ragged layouts on the stored edges: layout i has the bins start[i]:start[i + 1] of ia, ib (indices of edges)."""
    ia: np.ndarray
    ib: np.ndarray
    start: np.ndarray

    @property
    def n(self):
        return np.diff(self.start)

    @classmethod
    def snap(cls, edges, lays):
        ia, ib = loader.snap(edges, np.concatenate([a for a, _ in lays]), np.concatenate([b for _, b in lays]))
        return cls(ia, ib, np.concatenate([[0], np.cumsum([len(a) for a, _ in lays])]))

    @classmethod
    def draw(cls, edges, n, seed, workers=8):
        """n layouts of ``mixed_layout``; layout i has its own generator (*seed, i), so the workers do not matter."""
        cuts = [(a, min(a + 2000, n)) for a in range(0, n, 2000)]
        f = partial(_draw, edges, tuple(seed))
        if len(cuts) < 3 or workers < 2:
            parts = list(map(f, cuts))
        else:
            with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
                parts = list(ex.map(f, cuts))
        return cls(np.concatenate([p.ia for p in parts]), np.concatenate([p.ib for p in parts]),
                   np.concatenate([[0], np.cumsum(np.concatenate([p.n for p in parts]))]))


def _draw(edges, seed, cut):
    return Layouts.snap(edges, [mixed_layout(np.random.default_rng([*seed, i])) for i in range(*cut)])


def _segments(start, idx):
    """Positions of the bins of the layouts idx in the flat arrays, one after the other."""
    n = start[idx + 1] - start[idx]
    first = np.cumsum(n) - n
    return np.repeat(start[idx] - first, n) + np.arange(n.sum()), n, first


def draw_noise(rng, noise: NoiseConfig, lo, hi, n, first):
    """(sigma flat, dict per spectrum) for spectra whose bins lo, hi lie one after the other (n bins each, starting at first)."""
    B = len(n)
    level = np.exp(rng.uniform(*np.log(noise.level_ppm), B))
    shaped = rng.random(B) < noise.p_shaped
    coef = rng.uniform(0.0, noise.curve_sd, (B, 1)) * rng.standard_normal((B, 4))
    dex = np.exp(rng.uniform(*np.log(noise.scatter_dex), B))
    scatter = rng.standard_normal(len(lo))
    a, b = np.log(noise.lam_range)
    x = 2 * (np.log((lo + hi) / 2) - a) / (b - a) - 1
    g = (np.polynomial.legendre.legvander(x, 4)[:, 1:] * np.repeat(coef, n, 0)).sum(1)
    w = np.log(hi / lo)
    g = g - np.repeat(np.add.reduceat(w * g, first) / np.add.reduceat(w, first), n)
    g = np.clip(g, -np.log(noise.curve_clip), np.log(noise.curve_clip))
    factor = np.where(np.repeat(shaped, n), np.exp(g) * 10 ** (np.repeat(dex, n) * scatter), 1.0)
    return testsets.sigma(lo, hi, np.repeat(level, n)) * factor, dict(level=level, shaped=shaped)


def class_tops(classes, longest):
    """[(padded length, micro-batch)] from ``classes`` = [[length, micro-batch], ...]; the last length is replaced by the longest layout (multiple of 32)."""
    top = -(-int(longest) // 32) * 32
    out = [(int(p), int(b)) for p, b in classes]
    if any(b < 1 for _, b in out) or [p for p, _ in out] != sorted({p for p, _ in out}):
        raise ValueError(f"classes {classes}: need rising lengths and micro-batches >= 1")
    keep = [c for c in out[:-1] if c[0] < top]
    return keep + [(top, out[-1][1])]


def split(n, tops):
    """Micro-batches of spectra with n bins: list of (padded length, rows [b], real [b] bool). Empty classes give none; dummies repeat the first row."""
    out, below = [], 0
    for top, size in tops:
        idx = np.flatnonzero((n > below) & (n <= top))
        for a in range(0, len(idx), size):
            r = idx[a:a + size]
            out.append((top, np.concatenate([r, np.full(size - len(r), r[0])]), np.arange(size) < len(r)))
        below = top
    if len(n) and n.max() > below:
        raise ValueError(f"layout with {n.max()} bins, the longest class has {below}")
    return out


def spectra(db: Database, lay: Layouts, noise: NoiseConfig, rng, rows, idx, tops, weight):
    """Micro-batches (dicts) of the spectra (planet rows[i], layout idx[i]) with noise from rng, which does not depend on the classes.
    lo, hi, y, sigma float32 [b, top], mask, z float32 [b, d], w float32 [b]; rows = position in the draw, real = no dummy, shaped = noise with curve and scatter."""
    pos, n, first = _segments(lay.start, idx)
    ia, ib = lay.ia[pos], lay.ib[pos]
    lo, hi = db.edges[ia], db.edges[ib]
    sigma, per = draw_noise(rng, noise, lo, hi, n, first)
    eps = sigma * rng.standard_normal(len(lo))
    z = db.z(rows).astype(np.float32)
    out = []
    for top, r, real in split(n, tops):
        m = np.arange(top)[None] < n[r, None]
        at = (first[r, None] + np.arange(top)[None])[m]
        A, B = np.zeros((2, len(r), top), np.int32)
        A[m], B[m] = ia[at], ib[at]
        y = loader.bin_cpu(db.packed, db.offset, db.step, rows[r], db.edges, A, B, n[r])
        d = dict(lo=np.ones(m.shape, np.float32), hi=np.full(m.shape, 2, np.float32), y=y, sigma=np.ones(m.shape, np.float32), mask=m)
        d["lo"][m], d["hi"][m], d["sigma"][m] = lo[at], hi[at], sigma[at]
        d["y"][m] = y[m] + eps[at]
        out.append(d | dict(z=z[r], w=np.where(real, weight, 0.0).astype(np.float32), rows=r, real=real, shaped=per["shaped"][r]))
    return out


class Steps:
    """Training steps: ``step(s)`` gives the micro-batches of step s."""

    def __init__(self, db, lay, noise, tops, batch_size, seed, stream=0, n_train=None):
        self.db, self.lay, self.noise, self.tops, self.batch_size, self.seed, self.stream = db, lay, noise, tops, batch_size, seed, stream
        self.n_train = len(db.theta) if n_train is None else n_train

    def draw(self, s):
        """(generator, planets, layouts) of step s."""
        rng = np.random.default_rng([self.seed, STEP_STREAM, self.stream, s])
        return rng, rng.integers(self.n_train, size=self.batch_size), rng.integers(len(self.lay.n), size=self.batch_size)

    def step(self, s):
        return spectra(self.db, self.lay, self.noise, *self.draw(s), self.tops, 1.0 / self.batch_size)


def fixed_set(db, n, seed, noise, classes, workers=8):
    """The first n planets of db, each with its own layout and noise, the same for every run (validation, memorization check)."""
    lay = Layouts.draw(db.edges, n, (seed, LAYOUT_STREAM), workers)
    return spectra(db, lay, noise, np.random.default_rng([seed, STEP_STREAM]), np.arange(n), np.arange(n), class_tops(classes, lay.n.max()), 1.0 / n)
