"""
Config-driven training of a (repulsive) ensemble.

    python -m source_jax.run --config runs/<YYYY_MM_DD>_<name>/config.toml [--set train.beta=10 ...]

Config (TOML), all sections optional:
    [data]   n_train (int, default all training rows), subset_seed (int), split ("grouped" = by planet, default since
             2026-11-26; "random" = the old split by spectrum), split_seed, n_bins (52 = with bin_00, default since 2026-11-26;
             51 = the old input). Configs of runs before 2026-11-26 set split and n_bins explicitly (DATA_DEFAULTS).
    [model]  fields of source_jax.models.cnn.CNNConfig; in_length defaults to data.n_bins
    [train]  fields of source_jax.train.TrainConfig; lr_schedule defaults to "cosine_restarts" (TRAIN_DEFAULTS, as TrainConfig;
             it was "constant_decay" from 2026-11-26 to 2026-12-07, configs of that period pin it).
    [run]    out_dir (default: <config dir>/out), matmul_precision ("highest" default, or "default"=TF32)

Outputs in out_dir: ensemble.eqx + meta.json, history.jsonl, config_resolved.json,
checkpoint/ while training
(every train.checkpoint_every epochs; an existing one is resumed from; removed when the run is complete),
predictions_{val,test}.npz with ``predictions`` [M, N, 6, (mu, sigma^2)] in ORIGINAL units
(the format of the PyTorch ensemble_predictions.npz), ``labels`` [N, 6] in original units and, with
``global_sigma``, ``sigma2_global`` [N, 6] (the global sigma_syst head, original units).
"""

from __future__ import annotations

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")  # GPU is shared

import argparse
import json
import tomllib
from dataclasses import asdict, fields
from pathlib import Path

import jax
import numpy as np


# Defaults for new runs (Marco, 2026-11-26). source_jax.data.load_dataset keeps the old ones (random, 51).
DATA_DEFAULTS = {"split": "grouped", "n_bins": 52}
# Schedule for new runs: cosine with restarts (Marco, 2026-12-07, slice 006 review). From 2026-11-26 to 2026-12-07 the default was
# "constant_decay" (warmup, constant lr, linear decay), but slice 006 stage 0 kept cosine (one final decay trades NLL against RMSE,
# RESULTS 2026-11-26) and every experiment since used cosine. Configs written in that period that rely on constant_decay pin it.
TRAIN_DEFAULTS = {"lr_schedule": "cosine_restarts"}


def resolve_data_model(cfg: dict) -> tuple[dict, dict]:
    """([data] kwargs for load_dataset with DATA_DEFAULTS filled in, [model] dict with in_length = n_bins)."""
    d = {**DATA_DEFAULTS, **cfg.get("data", {})}
    m = dict(cfg.get("model", {}))
    m.setdefault("in_length", d["n_bins"])
    if m["in_length"] != d["n_bins"]:
        raise ValueError(f"model.in_length = {m['in_length']} but data.n_bins = {d['n_bins']}")
    return d, m


def resolve_train(cfg: dict) -> dict:
    """[train] kwargs for TrainConfig with TRAIN_DEFAULTS filled in."""
    return {**TRAIN_DEFAULTS, **cfg.get("train", {})}


def _parse_value(v: str):
    try:
        return json.loads(v)
    except json.JSONDecodeError:
        return v


def load_config(path: Path, overrides: list[str] = ()) -> dict:
    cfg = tomllib.loads(Path(path).read_text())
    for o in overrides:
        k, v = o.split("=", 1)
        sec, name = k.split(".", 1)
        cfg.setdefault(sec, {})[name] = _parse_value(v)
    return cfg


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", nargs="*", default=[], help="overrides: section.key=value")
    parser.add_argument("--out", default=None, help="override [run] out_dir")
    args = parser.parse_args(argv)

    cfg = load_config(args.config, args.set)
    run = cfg.get("run", {})
    jax.config.update("jax_default_matmul_precision", run.get("matmul_precision", "highest"))

    from source_jax.data import load_dataset
    from source_jax.models.cnn import CNNConfig, n_params
    from source_jax.train import (
        TrainConfig,
        fsync_paths,
        predict,
        predictions_original_units,
        remove_checkpoint,
        save_ensemble,
        train,
    )

    out = Path(args.out or run.get("out_dir") or Path(args.config).parent / "out")
    out.mkdir(parents=True, exist_ok=True)

    d, m = resolve_data_model(cfg)
    data = load_dataset(**d)
    model_cfg = CNNConfig.from_dict(m)
    tnames = {f.name for f in fields(TrainConfig)}
    unknown = set(cfg.get("train", {})) - tnames
    if unknown:
        raise ValueError(f"unknown [train] keys: {unknown}")
    train_cfg = TrainConfig(**resolve_train(cfg))
    resolved = dict(data=d, model=asdict(model_cfg), train=asdict(train_cfg), run=run,
                    n_train=len(data.x_train), n_eval={k: len(v[0]) for k, v in data.eval_splits().items()},
                    devices=[str(x) for x in jax.devices()])
    (out / "config_resolved.json").write_text(json.dumps(resolved, indent=2))
    print(json.dumps(resolved, indent=2))

    ckpt = out / "checkpoint"  # resumed from automatically if present (e.g. after a crash)
    res = train(data, model_cfg, train_cfg, log_path=out / "history.jsonl", ckpt_dir=ckpt)
    print(f"params per member: {n_params(res.models) // train_cfg.n_members:,}")
    print(f"best epochs: {res.best_epoch.tolist()}, train time {res.train_seconds:.0f}s")
    save_ensemble(out, res, model_cfg, train_cfg)

    for split, (x, y) in data.eval_splits().items():  # val, test (+ ood_val, ood_test with a holdout)
        mu, s2 = predict(res.models, res.states, x, train_cfg.eval_batch_size)
        m = train_cfg.n_members
        extra = {}
        if train_cfg.global_sigma:  # slot M = global sigma_syst head (original units)
            extra["sigma2_global"] = data.scaler.inverse_sigma2(s2[m].astype(np.float64)).astype(np.float32)
        np.savez_compressed(
            out / f"predictions_{split}.npz",
            predictions=predictions_original_units(mu[:m], s2[:m], data.scaler),
            labels=data.scaler.inverse_mu(y.astype(np.float64)).astype(np.float32),
            **extra,
        )
    fsync_paths(out / "config_resolved.json", out / "history.jsonl",
                *(out / f"predictions_{split}.npz" for split in data.eval_splits()))
    remove_checkpoint(ckpt)  # only now: all outputs are on disk
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
