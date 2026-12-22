"""Data sets with PLATON (slice 017, step 8).
    python -m source_jax.platon_sim.generate --config runs/<run>/config.toml [--out DIR] [--n N] [--seed S] [--dry-run]

Prior, two choices. Default, as our ABC data: planets (T, R_p, M_p, R_star, T_star) drawn from the rows of the ABC table with T <= t_max, so planets keep their ABC
frequency. With ``[planet_ranges]`` in the config (slice 018): T (K), rp, mp (Jupiter), rs (Sun) independent and uniform in these ranges, no table is
read, and the star temperature is ``t_star`` (it only decides which planets count as unbound). In both cases log10 mixing ratios uniform in the ranges ``log_x`` of the config, independent of the planet. Clear, isothermal (``single.py``). Planets that PLATON calls
unbound are replaced by new draws and counted (``rejected`` in meta.json). With ``max_depth`` set, spectra whose transit depth (fraction of the star) exceeds it in
any cell are replaced in the same way and counted separately (``too_deep``); slice 018 uses 1.0: a deeper spectrum is impossible (the atmosphere would cover more than the star). Noise-free: noise and bins are added later (``store.rebin``).

Output: ``shard_00000.npz`` ... (depth float32 [n, M]; theta = T, log X of the gases in the order of ``log_x`` = ``param_names`` in meta.json; rp, mp, rs, ts; planet; abc_row only for ABC planets) and ``meta.json``
(edges of the stored cells, the whole config with its defaults, PLATON's physics switches, versions). Every shard has its own seed (seed, number), so finished shards are skipped on a restart
and a larger set contains the smaller one. ``planet`` numbers the distinct planets: use it to split by planet (uniform prior: every spectrum has its own
planet; make validation and test sets with other seeds). ``storage = "uint16"``: packed spectra (``store.pack``), read back by ``load``.
``--dry-run`` prints the settings and the size and computes nothing."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import tomllib
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import single as S
from . import store

LOG_X = dict(H2O=(-9.0, -3.0), CO2=(-9.0, -4.0), CH4=(-9.0, -3.0), CO=(-6.0, -3.0), NH3=(-9.0, -4.0))   # ABC priors, as atmo/generator.py

PLANET_KEYS = ("T", "rp", "mp", "rs")


@dataclass(frozen=True)
class Config:
    n: int = 10_000
    shard_size: int = 5_000
    batch: int = 250
    seed: int = 0
    t_max: float = S.T_MAX
    lam_min: float = 0.49
    lam_max: float = 7.9
    coarsen: int = 8                  # stored R = 20,000 / coarsen
    planets: str = "data/abc/abc_level1.npz"
    # Do not change these defaults: meta.json files from before 2026-12-21 do not have the fields, and were made with these values.
    p_top: float = 1e-4               # Pa
    p_bottom: float = 1e6             # Pa; the planet radius is defined here
    n_layers: int = 100
    he_h2: float = 0.17
    log_x: dict = field(default_factory=lambda: dict(LOG_X))   # gas -> (min, max) of log10 X; [log_x] in the toml replaces the whole table
    # Slice 018. Same rule: older meta.json files lack these fields and were made with the defaults.
    planet_ranges: dict = field(default_factory=dict)          # T, rp, mp, rs -> (min, max), uniform; empty = planets of the ABC table
    t_star: float = 5772.0            # K, all stars, only with planet_ranges (PLATON's default, the Sun)
    storage: str = "float32"          # or "uint16"
    # Slice 018 (Marco, 2026-12-22). Same rule; default None = no cut, as all data sets before it.
    max_depth: float | None = None    # replace spectra deeper than this (transit depth as a fraction) anywhere; 1.0 = physically possible only

    def __post_init__(self):
        object.__setattr__(self, "planet_ranges", {k: [float(a) for a in r] for k, r in self.planet_ranges.items()})
        if self.planet_ranges:
            if set(self.planet_ranges) != set(PLANET_KEYS):
                raise ValueError(f"planet_ranges needs exactly {PLANET_KEYS}, got {tuple(self.planet_ranges)}")
            for k, r in self.planet_ranges.items():
                if len(r) != 2 or not 0 < r[0] <= r[1]:
                    raise ValueError(f"planet_ranges.{k} = {r}: need [min, max] with 0 < min <= max")
            if self.planet_ranges["T"][0] < S.T_MIN or self.planet_ranges["T"][1] > self.t_max:
                raise ValueError(f"planet_ranges.T = {self.planet_ranges['T']} outside {S.T_MIN}-{self.t_max} K")
        if self.max_depth is not None and not self.max_depth > 0:
            raise ValueError(f"max_depth = {self.max_depth}: need > 0 or None")
        if self.storage not in ("float32", "uint16"):
            raise ValueError(f"unknown storage {self.storage!r}")
        object.__setattr__(self, "log_x", {g: [float(a) for a in r] for g, r in self.log_x.items()})   # lists, as json gives them back
        for g, r in self.log_x.items():
            if len(r) != 2 or not r[0] <= r[1] <= 0:
                raise ValueError(f"log_x.{g} = {r}: need [min, max] with min <= max <= 0")
        if sum(10 ** r[1] for r in self.log_x.values()) >= 1:
            raise ValueError("the largest mixing ratios add up to more than 1")

    def atmosphere(self) -> S.Atmosphere:
        return S.Atmosphere(tuple(self.log_x), self.he_h2, self.p_top, self.p_bottom, self.n_layers)


def planet_table(path, t_max):
    z = np.load(path)
    cols = {k: z[v] for k, v in dict(T="planet_temp_model", rp="planet_radius", mp="planet_mass", rs="star_radius", ts="star_temperature").items()}
    _, planet = np.unique(np.stack(list(cols.values()), 1), axis=0, return_inverse=True)
    row = np.where(cols["T"] <= t_max)[0]
    return {k: v[row] for k, v in cols.items()} | dict(abc_row=row, planet=planet.ravel()[row])


def draw_planets(rng, table, cfg: Config):
    """``cfg.batch`` planets: rows of the ABC table, or uniform in ``planet_ranges`` (then ``table`` is not used)."""
    if not cfg.planet_ranges:
        i = rng.integers(len(table["T"]), size=cfg.batch)
        return {k: v[i] for k, v in table.items()}
    lo, hi = np.array([cfg.planet_ranges[k] for k in PLANET_KEYS]).T
    u = rng.uniform(lo, hi, (cfg.batch, len(lo)))
    return dict(zip(PLANET_KEYS, u.T)) | dict(ts=np.full(cfg.batch, cfg.t_star))


def make_shard(run, table, cfg: Config, number: int, size: int):
    """One shard; ``run(T, log_x, rp, mp, rs, ts)`` -> (depth, unbound). Returns (arrays, number of unbound planets, number of spectra deeper than
    ``cfg.max_depth``); both are replaced by new draws."""
    rng, parts, have, rejected, too_deep = np.random.default_rng([cfg.seed, number]), [], 0, 0, 0
    lo, hi = np.array(list(cfg.log_x.values())).T
    while have < size:
        p = draw_planets(rng, table, cfg)
        log_x = rng.uniform(lo, hi, (cfg.batch, len(lo)))
        depth, unbound = run(p["T"], log_x, p["rp"], p["mp"], p["rs"], p["ts"])
        if not np.isfinite(depth[~unbound]).all():
            raise FloatingPointError(f"shard {number}: non-finite depth of a bound planet")
        deep = np.zeros(len(unbound), bool)
        if cfg.max_depth is not None:
            deep[~unbound] = depth[~unbound].max(1) > cfg.max_depth
        ok = ~unbound & ~deep
        keep = np.where(ok)[0][: size - have]
        last = keep[-1] + 1 if len(keep) == size - have and len(keep) else cfg.batch
        rejected += int(unbound[:last].sum())
        too_deep += int(deep[:last].sum())
        have += len(keep)
        parts.append(dict(depth=depth[keep].astype(np.float32), theta=np.column_stack([p["T"], log_x])[keep],
                          **{k: v[keep] for k, v in p.items() if k != "T"}))
    out = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    if "planet" not in out:
        out["planet"] = number * cfg.shard_size + np.arange(size)
    return out, rejected, too_deep


def generate(cfg: Config, out: Path):
    import platon

    from . import forward as F

    out.mkdir(parents=True, exist_ok=True)
    meta_file = out / "meta.json"
    old = json.loads(meta_file.read_text()) if meta_file.exists() else None
    same = lambda c: json.dumps({k: v for k, v in asdict(c).items() if k != "n"})  # noqa: E731  (json: the order of the gases counts)
    if old and same(Config(**old["config"])) != same(cfg):
        raise ValueError(f"{out} holds a data set with another config")
    table = None if cfg.planet_ranges else planet_table(cfg.planets, cfg.t_max)
    atm = cfg.atmosphere()
    calc = F.range_calculator(cfg.lam_min, cfg.lam_max, atm.gases, ref_pressure=atm.p_bottom)
    model = F.unbinned(F.make(calc=calc, atm=atm), calc)
    edges = store.coarse_edges(model.lam, cfg.coarsen)
    if cfg.lam_min <= S.LAM_GRID_MIN:       # PLATON never returns its first point (0.2 um): stretch the first cell by 1/2 point to start there
        edges[0] = S.LAM_GRID_MIN

    def run(T, log_x, rp, mp, rs, ts):
        return tuple(np.asarray(a) for a in F.depths(model, T, log_x, rp, mp, rs, ts, coarsen=cfg.coarsen))

    commit = subprocess.run(["git", "-C", str(Path(platon.__file__).parent), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    meta = dict(config=asdict(cfg), platon=platon.__version__, platon_commit=commit, param_names=["T", *(f"log_{g}" for g in atm.gases)],
                platon_settings={k: str(v) if v == np.inf else v for k, v in F.SETTINGS.items()},
                edges_um=edges.tolist(), rejected=old["rejected"] if old else {}, too_deep=old.get("too_deep", {}) if old else {},
                seconds=old["seconds"] if old else {})
    for number in range(-(-cfg.n // cfg.shard_size)):
        size = min(cfg.shard_size, cfg.n - number * cfg.shard_size)
        f = out / f"shard_{number:05d}.npz"
        if f.exists():
            with np.load(f) as done:
                if len(done["theta"]) >= size:
                    continue
        t0 = time.time()
        arrays, rejected, too_deep = make_shard(run, table, cfg, number, size)
        if cfg.storage == "uint16":
            arrays["depth"], arrays["offset"], arrays["step"] = store.pack(arrays["depth"])
        tmp = out / f".{f.name}.tmp"
        with tmp.open("wb") as h:
            np.savez(h, **arrays)
        os.replace(tmp, f)
        meta["rejected"][str(number)], meta["too_deep"][str(number)], meta["seconds"][str(number)] = rejected, too_deep, round(time.time() - t0, 2)
        meta_file.write_text(json.dumps(meta))
        print(f"{f.name}: {size} spectra, {rejected} planets rejected (unbound), {too_deep} spectra deeper than max_depth, {time.time() - t0:.1f} s", flush=True)


def _headers(f):
    """{key: (shape, dtype)} of the arrays in an .npz file, from the .npy headers only (no data read)."""
    out = {}
    with zipfile.ZipFile(f) as z:
        for name in z.namelist():
            with z.open(name) as h:
                version = np.lib.format.read_magic(h)
                read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
                shape, _, dtype = read(h)
            out[name.removesuffix(".npy")] = (shape, dtype)
    return out


def load(out, unpack=True):
    """(dict of arrays, meta) of a finished data set. Packed spectra become float32 (twice the memory) unless ``unpack=False``.

    Arrays are allocated once and filled shard by shard, so the peak memory is the result plus one shard
    (before 2026-12-22: all shards, their concatenation and the unpacked copy at the same time)."""
    out = Path(out)
    meta = json.loads((out / "meta.json").read_text())
    files = sorted(out.glob("shard_*.npz"))
    heads = [_headers(f) for f in files]
    sizes = [h["theta"][0][0] for h in heads]
    unpack = unpack and "step" in heads[0]
    d = {}
    for k, (shape, dtype) in heads[0].items():
        if unpack and k in ("offset", "step"):
            continue
        d[k] = np.empty((sum(sizes), *shape[1:]), np.float32 if unpack and k == "depth" else dtype)
    start = 0
    for f, size in zip(files, sizes):
        with np.load(f) as s:
            for k in d:
                if unpack and k == "depth":
                    d[k][start:start + size] = store.unpack(s["depth"], s["offset"], s["step"])
                else:
                    d[k][start:start + size] = s[k]
        start += size
    return d, meta


def describe(cfg: Config) -> str:
    """All settings and the approximate size, without PLATON."""
    cells = int(np.log(cfg.lam_max / cfg.lam_min) * S.R_GRID / cfg.coarsen)
    size = cfg.n * cells * (2 if cfg.storage == "uint16" else 4) / 1e9
    lines = [f"{k:14s} {v}" for k, v in asdict(cfg).items()]
    return "\n".join([*lines, f"-> {cfg.n} spectra, {cells} cells at R = {S.R_GRID // cfg.coarsen}, about {size:.2f} GB"])


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--config", required=True)
    a.add_argument("--out")
    a.add_argument("--n", type=int, help="instead of the config's")
    a.add_argument("--seed", type=int, help="instead of the config's")
    a.add_argument("--dry-run", action="store_true", help="print the settings, compute nothing")
    a = a.parse_args()
    cfg = Config(**tomllib.loads(Path(a.config).read_text()) | {k: getattr(a, k) for k in ("n", "seed") if getattr(a, k) is not None})
    if a.dry_run:
        raise SystemExit(print(describe(cfg)))
    generate(cfg, Path(a.out or Path(a.config).parent / "out" / "data"))
