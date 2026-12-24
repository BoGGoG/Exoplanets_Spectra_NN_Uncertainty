"""Stack separately trained networks into one ensemble (slice 019). The result is a run directory that ``train.load`` reads like any other; it cannot be resumed.

    JAX_PLATFORMS=cpu PYTHONPATH=. $JPY -m source_jax.platon_sim.ensemble out/<ensemble> out/<run> out/<run> [...]"""

import json
import sys
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp

from . import train as T


def combine(out, runs):
    """Writes ensemble.eqx, config.json and result.json (with the names of the members). The runs may differ in the seed only."""
    out, runs = Path(out), [Path(r) for r in runs]
    if len({r.resolve() for r in runs}) != len(runs) or len(runs) < 2:
        raise ValueError("two or more different runs needed")
    if out.exists():                                           # its evaluation files would belong to other weights
        raise FileExistsError(f"{out} exists: use another name")
    missing = [r.name for r in runs if not (r / "result.json").exists()]
    if missing:
        raise ValueError(f"not finished: {missing}")
    models, configs = zip(*(T.load(r) for r in runs))
    for r, c in zip(runs[1:], configs[1:]):
        bad, _ = T.differences(configs[0], c, free=("train.seed",))
        if bad:
            raise ValueError(f"{r.name} differs from {runs[0].name}: {bad}")
    if len({c["train"]["seed"] for c in configs}) != len(runs):
        raise ValueError("two runs have the same seed")
    arrays, static = zip(*(eqx.partition(m, eqx.is_array) for m in models))
    stacked = eqx.combine(jax.tree_util.tree_map(lambda *a: jnp.concatenate(a), *arrays), static[0])
    config = json.loads(json.dumps(configs[0]))
    config["train"] |= dict(n_members=sum(c["train"]["n_members"] for c in configs), seed=None)
    names = [r.name for r in runs]
    out.mkdir(parents=True)
    T._save_weights(out / "ensemble.eqx", stacked)
    for name, d in (("config.json", config), ("members.json", names), ("result.json", dict(combined_from=names))):
        T._write(out / name, json.dumps(d, indent=1))
    return stacked, config


if __name__ == "__main__":
    combine(sys.argv[1], sys.argv[2:])
    print(f"{sys.argv[1]}: {len(sys.argv) - 2} runs")
