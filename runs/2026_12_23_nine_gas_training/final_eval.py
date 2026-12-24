"""Slice 019, step 7: the final evaluation, once, after the freeze (R6). Run from the repo root with PYTHONPATH=. ; E = out/<ensemble>.

    python <this file> rehearse E [--n 400]     validation planets in the file format of the test sets, and the D sets used for planning; checked against
                                                evaluate_dev.py / diagnose.py -> E/rehearsal/. Never opens a sealed file.
    python <this file> freeze E                 fingerprint of weights, config and code -> E/freeze.json; copy its text into the slice log
    python <this file> run E --unseal           the sealed sets: A-C, planets 100-9,999, and D_random_snapped -> E/final/. Only with Marco's OK.

``run`` refuses without a freeze, if anything frozen has changed, if retrievals are missing, and after a finished evaluation. An interrupted one can be repeated
(same freeze; finished sets are kept). Scores: density of the mixture (R7), prior-sd units z = (u - 1/2) sqrt(12), nats per unit prior cube."""
import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE, ROOT = Path(__file__).resolve().parent, Path(__file__).resolve().parents[2]
SETS, RETRIEVALS = ROOT / "runs/2026_12_22_nine_gas_test_sets/out", ROOT / "runs/2026_12_22_nine_gas_retrievals/out"
D_DEV, D_FINAL, LEVELS = ("D_ariel", "D_nirspec_prism", "D_soss_g395h_lrs"), "D_random_snapped", (10, 30, 100)
SKIP, N_TEST = 100, 10_000                        # planets 0-99 are those of the D sets: left out of the score
DETECTED, VISIBLE = 0.3, 10.0                      # posterior sd < 0.3 prior sd; feature S/N > 10
GROUPS = (["C_soss_g395h_lrs"], ["A_random_snapped", "C_ariel"], ["B_random_exact", "C_wfc3_g141"], ["C_miri_mrs", "C_wfc3_g102"], ["C_niriss_soss", "C_wfc3_g280"],
          ["C_nirspec_g235h", "C_nirspec_g395h"], ["C_nirspec_prism", "C_nirspec_g140h", "C_miri_lrs"])
NAMES = sorted(n for g in GROUPS for n in g)


# ---------------------------------------------------------------------------------------------------------------------- predictions
def predict(models, spectra, batch=40):
    """(mu [M, n, d], L [M, n, d, d]) of spectra (lo, hi, y, sigma) with any numbers of bins."""
    from source_jax.platon_sim import train as T
    size, mu, L = np.array([len(s[0]) for s in spectra]), None, None
    order = np.argsort(size, kind="stable")
    for a in range(0, len(size), batch):
        rows = order[a:a + batch]
        full = np.concatenate([rows, np.full(batch - len(rows), rows[0])])
        top = -(-int(size[full].max()) // 64) * 64                                   # few shapes to compile
        x = [np.full((batch, top), v, np.float32) for v in (1, 2, 0, 1)]
        mask = np.arange(top)[None] < size[full][:, None]
        for i, j in enumerate(full):
            for k in range(4):
                x[k][i, :size[j]] = spectra[j][k]
        m, c = (np.asarray(v, float)[:, :len(rows)] for v in T._apply(models, *x, mask))
        if mu is None:
            mu, L = np.full((len(m), len(size), m.shape[-1]), np.nan), np.full((len(m), len(size), *c.shape[-2:]), np.nan)
        mu[:, rows], L[:, rows] = m, c
    if not (np.isfinite(mu).all() and np.isfinite(L).all()):
        raise RuntimeError("predictions are not finite")
    return mu, L


def to_z(theta, outputs):
    low, high = np.array(outputs["low"]), np.array(outputs["high"])
    return ((theta - low) / (high - low) - 0.5) * np.sqrt(12)


def score_set(ens, sets, name, out):
    """Predictions and scores of one set A-C, all levels -> out/<name>.npz."""
    from source_jax.platon_sim import density, retrieval, testsets
    from source_jax.platon_sim import train as T
    models, config = T.load(ens)
    d, meta = testsets.read(sets / name, pad=False)
    o, n = config["outputs"], len(d["n"])
    if meta["name"] != name or meta["param_names"][:len(o["names"])] != o["names"] or not np.array_equal(d["index"], np.arange(n)) or n <= SKIP:
        raise ValueError(f"{name}: not the expected file")
    start = np.concatenate([[0], np.cumsum(d["n"])])
    cut = [slice(start[i], start[i + 1]) for i in range(SKIP, n)]
    z = to_z(d["theta"][SKIP:, :len(o["names"])], o)
    if np.abs(z).max() > np.sqrt(3) + 1e-3:
        raise ValueError(f"{name}: truth outside the prior")
    r = dict(planet=np.arange(SKIP, n), n_bins=d["n"][SKIP:], z=z, names=o["names"])
    for level in LEVELS:
        s = d[f"sigma_{level}"]
        mu, L = predict(models, [(d["lo"][c], d["hi"][c], d[f"y_{level}"][c], s[c]) for c in cut])
        m, sd = density.moments(mu, L)
        lp = density.log_prob_members(mu, L, z)
        r |= {f"mu_{level}": m, f"sd_{level}": sd, f"pit_{level}": density.pit(mu, L, z), f"nll_{level}": -density.log_prob(mu, L, z), f"nll_members_{level}": -lp,
              f"sn_{level}": np.array([float(retrieval.signal_to_noise(d["y_clean"][c], s[c])[0]) for c in cut])}
    tmp = out / f"{name}.tmp.npz"
    np.savez(tmp, **r)
    os.replace(tmp, out / f"{name}.npz")
    print(name, " ".join(f"{lv} ppm: {r[f'nll_{lv}'].mean():+.3f}" for lv in LEVELS), flush=True)


def against_retrievals(ens, files):
    """Network and retrieval on the same spectra (30 ppm); the spectra may have different numbers of bins."""
    from source_jax.platon_sim import density
    from source_jax.platon_sim import train as T
    models, config = T.load(ens)
    o, d = config["outputs"], len(config["outputs"]["names"])
    f = [dict(np.load(p)) for p in files]
    if any(list(x["names"][:d]) != o["names"] or float(x["level_ppm"]) != 30 or not bool(x["finished"]) for x in f):
        raise ValueError("other parameters or noise level, or a retrieval that is not finished")
    mu, L = predict(models, [(x["lo"], x["hi"], x["y"], x["sigma"]) for x in f])
    z = to_z(np.stack([x["truth"][:d] for x in f]), o)
    m, sd = density.moments(mu, L)
    r_mean, r_sd, r_pit, lnq = np.empty_like(m), np.empty_like(m), np.empty_like(m), np.empty(len(f))
    for i, x in enumerate(f):
        s, w = to_z(x["samples"][:, :d], o), x["weights"] / x["weights"].sum()
        r_mean[i] = w @ s
        r_sd[i] = np.sqrt(w @ (s - r_mean[i]) ** 2)
        r_pit[i] = w @ (s < z[i])
        lnq[i] = w @ density.log_prob(np.repeat(mu[:, i:i + 1], len(s), 1), np.repeat(L[:, i:i + 1], len(s), 1), s)
    return dict(names=o["names"], mu=m, sd=sd, pit=density.pit(mu, L, z), z=z, r_mean=r_mean, r_sd=r_sd, r_pit=r_pit, lnq=lnq, n_bins=[len(x["lo"]) for x in f],
                sn=np.array([float(x["sn"]) for x in f]), visible=np.array([bool(x["visible"]) for x in f]))


# -------------------------------------------------------------------------------------------------------------------------- summary
def share(hit, use):
    """% of the used cases that hit, and its standard error with the planets (rows) as independent units."""
    n = use.sum()
    if not n:
        return None
    p = (hit & use).sum() / n
    return [float(100 * p), float(100 * np.sqrt((((hit & use).sum(1) - p * use.sum(1)) ** 2).sum()) / n), int(n)]


def mean(v):
    return [float(v.mean()), float(v.std() / np.sqrt(len(v))), len(v)] if len(v) else None


def summarize_set(r, outputs):
    scale = (np.array(outputs["high"]) - np.array(outputs["low"])) / np.sqrt(12)     # prior sd in K or dex
    out = {}
    for level in LEVELS:
        z, m, sd, off, nll, sn = r["z"], r[f"mu_{level}"], r[f"sd_{level}"], np.abs(r[f"pit_{level}"] - 0.5), r[f"nll_{level}"], r[f"sn_{level}"]
        det, err, every = sd < DETECTED, np.abs(m - z) * scale, np.ones_like(z, bool)
        rows = dict(nll=mean(nll), nll_visible=mean(nll[sn > VISIBLE]), nll_single_networks=r[f"nll_members_{level}"].mean(1).tolist(), visible=float(100 * (sn > VISIBLE).mean()),
                    cover68=share(off < 0.6827 / 2, det), cover90=share(off < 0.45, det), cover68_all=share(off < 0.6827 / 2, every), cover90_all=share(off < 0.45, every),
                    cover68_visible=share((off < 0.6827 / 2)[sn > VISIBLE], det[sn > VISIBLE]), miss4=share(np.abs(m - z) > 4 * sd, det),
                    gas_factor2=share(err[:, 1:] < np.log10(2), det[:, 1:]))
        rows["curve"] = {f"{c:.2f}": share(off < c / 2, det) for c in np.arange(0.1, 1.0, 0.1)}
        rows["parameters"] = {str(n): dict(detected=float(100 * det[:, k].mean()), rmse=float(np.sqrt((err[:, k] ** 2).mean())), median_error=float(np.median(err[:, k])),
                                           rmse_detected=float(np.sqrt((err[det[:, k], k] ** 2).mean())) if det[:, k].any() else None, cover68=share((off < 0.6827 / 2)[:, k:k + 1], det[:, k:k + 1]))
                              for k, n in enumerate(r["names"])}
        out[str(level)] = rows
    return out


def summarize_retrievals(r):
    """The targets of D2 (center <= 0.3, width 0.85-1.2, median of all planets), the same for the visible ones, and for what the retrieval measures."""
    center, width, out = np.abs(r["mu"] - r["r_mean"]) / r["r_sd"], r["sd"] / r["r_sd"], {}
    for who, q in (("all", np.ones(len(center), bool)), ("visible", r["visible"])):
        c, w = np.median(center[q], 0), np.median(width[q], 0)
        out[who] = dict(planets=int(q.sum()), center=dict(zip(r["names"], c.tolist())), width=dict(zip(r["names"], w.tolist())), center_in_target=int((c <= 0.3).sum()),
                        width_in_target=int(((w >= 0.85) & (w <= 1.2)).sum()), differs=float(100 * (center[q] > 1).mean()), lnq=mean(r["lnq"][q]))
    q = (r["r_sd"] < DETECTED) & ((r["sn"] >= 10) & (r["sn"] <= 1000))[:, None]
    out["measured, S/N 10-1000"] = dict(cases=int(q.sum()), center=float(np.median(center[q])), width=float(np.median(width[q]))) if q.any() else None
    inside = lambda p: share(np.abs(p - 0.5) < 0.6827 / 2, np.ones_like(p, bool))  # noqa: E731
    return out | dict(cover68_network=inside(r["pit"]), cover68_retrieval=inside(r["r_pit"]))


def report(summary):
    f = lambda v, p=1: "   -   " if v is None else f"{v[0]:.{p}f} +- {v[1]:.{p}f}"  # noqa: E731
    print(f"\n{'set':20s} ppm  {'loss':>17s} {'visible':>17s} {'68 % (detected)':>16s} {'90 %':>14s} {'> 4 sd (%)':>14s} {'gas in factor 2':>15s}")
    for name, s in summary["sets"].items():
        for level, v in s.items():
            print(f"{name:20s} {level:>3s}  {f(v['nll'], 3):>17s} {f(v['nll_visible'], 3):>17s} {f(v['cover68']):>16s} {f(v['cover90']):>14s} {f(v['miss4'], 2):>14s} {f(v['gas_factor2']):>15s}")
    for name, v in summary["retrievals"].items():
        for who in ("all", "visible"):
            w = v[who]
            print(f"{name:20s} {who} ({w['planets']}): center in target {w['center_in_target']} of 10, width {w['width_in_target']} of 10; T {w['center']['T']:.2f} / {w['width']['T']:.2f}; {w['differs']:.1f} % differ; ln q {f(w['lnq'], 2)}")
        print(f"{name:20s} measured, S/N 10-1000: {v['measured, S/N 10-1000']}; truth inside 68 %: network {f(v['cover68_network'])}, retrieval {f(v['cover68_retrieval'])}")


def evaluate(ens, sets, out, d_sets, names=NAMES):
    """All sets in parallel processes, then the summary. A set that is already there is kept."""
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ | dict(JAX_PLATFORMS="cpu", PYTHONPATH=str(ROOT), OMP_NUM_THREADS="4", NUMBA_NUM_THREADS="4")
    jobs = []
    for g in GROUPS:
        todo = [n for n in g if n in names and not (out / f"{n}.npz").exists()]
        if todo:
            jobs.append(subprocess.Popen(["nice", "-n", "15", sys.executable, __file__, "_score", str(ens), "--sets", str(sets), "--out", str(out), "--names", *todo], env=env, cwd=ROOT))
    if any([p.wait() for p in jobs]):
        raise SystemExit("a part failed: repeat the command, finished sets are kept")
    outputs = json.loads((ens / "config.json").read_text())["outputs"]
    summary = dict(sets={}, retrievals={})
    for n in names:
        with np.load(out / f"{n}.npz") as f:
            summary["sets"][n] = summarize_set({k: f[k] for k in f.files}, outputs)
    for name, files in d_sets.items():
        r = against_retrievals(ens, files)
        np.savez(out / f"{name}.npz", **r)
        summary["retrievals"][name] = summarize_retrievals(r)
    report(summary)
    return summary


# -------------------------------------------------------------------------------------------------------------- freeze, run, rehearse
def fingerprint(ens):
    """sha256 of everything that decides the result."""
    files = [ens / "ensemble.eqx", ens / "config.json", Path(__file__).resolve(), *sorted((ROOT / "source_jax").rglob("*.py"))]
    each = {str(p.resolve().relative_to(ROOT)) if p.resolve().is_relative_to(ROOT) else str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    return dict(files=each, total=hashlib.sha256(json.dumps(each, sort_keys=True).encode()).hexdigest())


def d_files(name):
    return [RETRIEVALS / name / f"planet{i}_live250_seed0.npz" for i in range(100)]


def freeze(ens):
    if (ens / "final").exists():
        raise SystemExit("already evaluated: a changed network needs new test sets")
    git = lambda *c: subprocess.run(["git", "-C", str(ROOT), *c], capture_output=True, text=True, check=True).stdout.strip()  # noqa: E731
    dirty = git("status", "--porcelain", "--", "source_jax", str(Path(__file__).resolve()))
    if dirty:
        raise SystemExit(f"commit first:\n{dirty}")
    members = json.loads((ens / "members.json").read_text()) if (ens / "members.json").exists() else [ens.name]
    f = dict(ensemble=ens.name, members=members, commit=git("rev-parse", "HEAD"), time=datetime.datetime.now().isoformat(timespec="seconds")) | fingerprint(ens)
    (ens / "freeze.json").write_text(json.dumps(f, indent=1))
    print(f"For the slice log: frozen {f['time']}: `{ens.name}` ({', '.join(members)}), code `{f['commit'][:7]}`, weights + config + code sha256 `{f['total'][:16]}`; sealed sets not read.")


def run(ens, unseal):
    if not unseal:
        raise SystemExit("this reads the sealed sets, once: --unseal, only with Marco's OK")
    if not (ens / "freeze.json").exists():
        raise SystemExit("freeze first")
    frozen, now = json.loads((ens / "freeze.json").read_text()), fingerprint(ens)
    if frozen["total"] != now["total"]:
        raise SystemExit(f"changed since the freeze: {[k for k in frozen['files'].keys() | now['files'].keys() if frozen['files'].get(k) != now['files'].get(k)]}")
    out = ens / "final"
    if (out / "summary.json").exists():
        raise SystemExit("already evaluated")
    missing = [p.name for p in d_files(D_FINAL) if not p.exists()] + [n for n in NAMES if not (SETS / n / "data.npz").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} files missing, e.g. {missing[:3]}; nothing was read")
    mark = out / "UNSEALED.json"
    if mark.exists() and json.loads(mark.read_text())["freeze"] != frozen["total"]:
        raise SystemExit("unsealed before with another freeze")
    out.mkdir(exist_ok=True)
    if not mark.exists():
        mark.write_text(json.dumps(dict(freeze=frozen["total"], time=datetime.datetime.now().isoformat(timespec="seconds"))))
    s = evaluate(ens, SETS, out, {D_FINAL: d_files(D_FINAL)} | {n: d_files(n) for n in D_DEV})
    if any(len(np.load(out / f"{n}.npz")["planet"]) != N_TEST - SKIP for n in NAMES):
        raise SystemExit("not all planets were scored")
    (out / "summary.json").write_text(json.dumps(s | dict(freeze=frozen), indent=1))


def rehearsal_sets(config, n, where):
    """The recipe of the test sets (make.py) with validation planets and the seeds of diagnose.py, written by the same function."""
    import diagnose
    from source_jax.platon_sim import generate as G
    from source_jax.platon_sim import testsets as S
    path = config["train"]["val_data"]
    d, meta = G.load(path, unpack=False)
    d = {k: v[:n] for k, v in d.items() if isinstance(v, np.ndarray) and len(v) == len(d["theta"])}
    edges, packed, index = np.array(meta["edges_um"]), (d["depth"], d["offset"], d["step"]), np.arange(n)
    lay = S.random_layouts(n, seed=diagnose.LAYOUT_SEED)
    z = S.noise_z("random", [len(a) for a, _ in lay], diagnose.NOISE_SEED)
    base = dict(param_names=meta["param_names"], source=path, rehearsal=True)
    for name, ly in (("A_random_snapped", S.snapped(edges, lay)), ("B_random_exact", lay)):
        S.write(where, name, d, index, [a for a, _ in ly], [b for _, b in ly], S.bin_each(edges, packed, ly), z, base)
    for key, names in S.instrument_sets().items():
        lo, hi = S.instrument_bins(names)
        S.write(where, f"C_{key}", d, index, [lo] * n, [hi] * n, list(S.bin_fixed(edges, packed, lo, hi)), S.noise_z(f"C_{key}", [len(lo)] * n, diagnose.NOISE_SEED), base)


def rehearse(ens, n):
    import shutil
    from source_jax.platon_sim import testsets
    if sorted(["A_random_snapped", "B_random_exact", *(f"C_{k}" for k in testsets.instrument_sets())]) != NAMES:
        raise SystemExit("the list of sets is not complete")
    out = ens / "rehearsal"
    shutil.rmtree(out, ignore_errors=True)
    rehearsal_sets(json.loads((ens / "config.json").read_text()), n, out / "sets")
    mixed = [d_files(D_DEV[i % 3])[i] for i in range(100)]                            # different numbers of bins in one set, as in D_random_snapped
    s = evaluate(ens, out / "sets", out, {"D_mixed": mixed} | {k: d_files(k) for k in D_DEV})
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    worst = 0.0
    for name in NAMES:                                                               # the same spectra as in diagnose.py
        a, b = np.load(out / f"{name}.npz"), np.load(ens / f"twin_{name}.npz")
        for k in ("z", "n_bins", *(f"{q}_{lv}" for q in ("mu", "sd", "pit", "nll", "sn") for lv in LEVELS)):
            worst = max(worst, float(np.abs(a[k] - b[k][SKIP:n]).max()))
    dev, mix = np.load(ens / "dev.npz"), np.load(out / "D_mixed.npz")
    from source_jax.platon_sim import density
    for j, name in enumerate(D_DEV):
        a, (m, sd) = np.load(out / f"{name}.npz"), density.moments(dev[f"{name}_mu"], dev[f"{name}_L"])
        for k, b in dict(mu=m, sd=sd, r_mean=dev[f"{name}_r_mean"], r_sd=dev[f"{name}_r_sd"], lnq=dev[f"{name}_lnq"], z=dev[f"{name}_z"]).items():
            worst = max(worst, float(np.abs(a[k] - b).max()), float(np.abs(mix[k][j::3] - b[j::3]).max()))
    shutil.rmtree(out / "sets")
    print(f"\nrehearsal: largest difference to evaluate_dev.py and diagnose.py {worst:.1e}")
    if worst > 0.02:
        raise SystemExit("FAILED")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("rehearse", "freeze", "run", "_score"))
    p.add_argument("ens", type=Path)
    p.add_argument("--n", type=int, default=400)
    p.add_argument("--unseal", action="store_true")
    p.add_argument("--sets", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--names", nargs="*")
    a = p.parse_args()
    if a.what == "_score":
        if a.sets.resolve() == SETS.resolve() and not (a.out / "UNSEALED.json").exists():
            raise SystemExit("sealed")
        for one in a.names:
            score_set(a.ens, a.sets, one, a.out)
    else:
        os.environ["JAX_PLATFORMS"] = "cpu"
        {"rehearse": lambda: rehearse(a.ens, a.n), "freeze": lambda: freeze(a.ens), "run": lambda: run(a.ens, a.unseal)}[a.what]()
