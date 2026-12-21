"""Data sets with PLATON (slice 017, step 8).
    python -m source_jax.platon_sim.generate --config runs/<run>/config.toml [--out DIR]

Prior as our ABC data: planets (T, R_p, M_p, R_star, T_star) drawn from the rows of the ABC table with T <= t_max, so planets keep their ABC
frequency; log10 mixing ratios uniform in ``LOGX_RANGES``, independent of the planet. Clear, isothermal (``single.py``). Planets that PLATON calls
unbound are replaced by new draws and counted. Noise-free: noise and bins are added later (``store.rebin``).

Output: ``shard_00000.npz`` ... (depth float32 [n, M]; theta = T, log X of H2O, CO2, CH4, CO, NH3; rp, mp, rs, ts; abc_row, planet) and ``meta.json``
(edges of the stored cells, config, versions). Every shard has its own seed (seed, number), so finished shards are skipped on a restart
and a larger set contains the smaller one. ``planet`` numbers the distinct ABC planets: use it to split by planet."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import single as S
from . import store

LOGX_RANGES = np.array([(-9.0, -3.0), (-9.0, -4.0), (-9.0, -3.0), (-6.0, -3.0), (-9.0, -4.0)])   # ABC priors, as atmo/generator.py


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


def planet_table(path, t_max):
    z = np.load(path)
    cols = {k: z[v] for k, v in dict(T="planet_temp_model", rp="planet_radius", mp="planet_mass", rs="star_radius", ts="star_temperature").items()}
    _, planet = np.unique(np.stack(list(cols.values()), 1), axis=0, return_inverse=True)
    row = np.where(cols["T"] <= t_max)[0]
    return {k: v[row] for k, v in cols.items()} | dict(abc_row=row, planet=planet.ravel()[row])


def make_shard(run, table, cfg: Config, number: int, size: int):
    """One shard; ``run(T, log_x, rp, mp, rs, ts)`` -> (depth, unbound). Returns (arrays, number of rejected planets)."""
    rng, parts, have, rejected = np.random.default_rng([cfg.seed, number]), [], 0, 0
    while have < size:
        i = rng.integers(len(table["T"]), size=cfg.batch)
        log_x = rng.uniform(LOGX_RANGES[:, 0], LOGX_RANGES[:, 1], (cfg.batch, 5))
        p = {k: v[i] for k, v in table.items()}
        depth, unbound = run(p["T"], log_x, p["rp"], p["mp"], p["rs"], p["ts"])
        ok = ~unbound
        if not np.isfinite(depth[ok]).all():
            raise FloatingPointError(f"shard {number}: non-finite depth of an accepted planet")
        keep = np.where(ok)[0][: size - have]
        last = keep[-1] + 1 if len(keep) == size - have and len(keep) else cfg.batch
        rejected += int(unbound[:last].sum())
        have += len(keep)
        parts.append(dict(depth=depth[keep].astype(np.float32), theta=np.column_stack([p["T"], log_x])[keep],
                          **{k: p[k][keep] for k in ("rp", "mp", "rs", "ts", "abc_row", "planet")}))
    return {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}, rejected


def generate(cfg: Config, out: Path):
    import platon

    from . import forward as F

    out.mkdir(parents=True, exist_ok=True)
    meta_file = out / "meta.json"
    old = json.loads(meta_file.read_text()) if meta_file.exists() else None
    if old and {k: v for k, v in old["config"].items() if k != "n"} != {k: v for k, v in asdict(cfg).items() if k != "n"}:
        raise ValueError(f"{out} holds a data set with another config")
    table = planet_table(cfg.planets, cfg.t_max)
    calc = F.range_calculator(cfg.lam_min, cfg.lam_max)
    model = F.unbinned(F.make(calc=calc), calc)
    edges = store.coarse_edges(model.lam, cfg.coarsen)

    def run(T, log_x, rp, mp, rs, ts):
        return tuple(np.asarray(a) for a in F.depths(model, T, log_x, rp, mp, rs, ts, coarsen=cfg.coarsen))

    commit = subprocess.run(["git", "-C", str(Path(platon.__file__).parent), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    meta = dict(config=asdict(cfg), platon=platon.__version__, platon_commit=commit, param_names=["T", *(f"log_{g}" for g in S.GASES)],
                edges_um=edges.tolist(), rejected=old["rejected"] if old else {}, seconds=old["seconds"] if old else {})
    for number in range(-(-cfg.n // cfg.shard_size)):
        size = min(cfg.shard_size, cfg.n - number * cfg.shard_size)
        f = out / f"shard_{number:05d}.npz"
        if f.exists():
            with np.load(f) as done:
                if len(done["theta"]) >= size:
                    continue
        t0 = time.time()
        arrays, rejected = make_shard(run, table, cfg, number, size)
        tmp = out / f".{f.name}.tmp"
        with tmp.open("wb") as h:
            np.savez(h, **arrays)
        os.replace(tmp, f)
        meta["rejected"][str(number)], meta["seconds"][str(number)] = rejected, round(time.time() - t0, 2)
        meta_file.write_text(json.dumps(meta))
        print(f"{f.name}: {size} spectra, {rejected} planets rejected, {time.time() - t0:.1f} s", flush=True)


def load(out):
    """(dict of arrays, meta) of a finished data set."""
    out = Path(out)
    meta = json.loads((out / "meta.json").read_text())
    shards = [np.load(f) for f in sorted(out.glob("shard_*.npz"))]
    return {k: np.concatenate([s[k] for s in shards]) for k in shards[0].files}, meta


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--config", required=True)
    a.add_argument("--out")
    a = a.parse_args()
    generate(Config(**tomllib.loads(Path(a.config).read_text())), Path(a.out or Path(a.config).parent / "out" / "data"))
