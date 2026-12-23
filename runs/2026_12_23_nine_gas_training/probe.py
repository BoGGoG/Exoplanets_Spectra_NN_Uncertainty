"""Slice 019, step 2: GPU probe of the trainer. No training result: at most a few hundred steps, thrown away.

    PYTHONPATH=. $JPY <this file> classes|speed|resume|all [--cap-gb 4] [--limit-gb 20] [--members 1] [--n-train 10000]
    JAX_PLATFORMS=cpu PYTHONPATH=. $JPY <this file> all --tiny --out /tmp/probe        test of the script itself

classes  time and peak memory of one micro-batch (gradient, and prediction as in the evaluation) per length class and micro-batch size; one process per class,
         sizes rising, so the peak so far is that of the current size; picks per class the size with the shortest expected time per step -> classes.json
speed    the real step (batches from the background thread, gradient, update) and the real evaluation with these classes; run times for whole runs
resume   the trainer's command line: a run, the same run again, and one that is stopped and resumed; compares the checkpoints bit for bit

GPU safety: every measurement is a child process with a hard limit of --cap-gb for JAX. It starts only if memory in use + cap + 1 GB (CUDA context)
<= --limit-gb, and is killed if the total goes above --limit-gb. Only children of this script are ever stopped.
Any rejected update is an error. Writes OUT/{classes,speed,resume}.json (default OUT: out_probe next to this file)."""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import jax
import numpy as np

from source_jax.binning.model import SetConfig
from source_jax.platon_sim import batches as B
from source_jax.platon_sim import train as T

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "config.toml"
SIZES = {64: (64, 128, 256, 512), 128: (32, 64, 128, 256), 256: (16, 32, 64, 128), 512: (8, 16, 32, 64), 2048: (2, 4, 8, 16, 32)}
TINY_SIZES = {64: (4, 8), 2048: (2, 4)}
TINY = {"model.d_model": 16, "model.n_heads": 2, "model.n_layers": 1, "train.batch_size": 20, "train.n_val": 24, "train.classes": [[64, 8], [2048, 2]]}
MEMORY_ERRORS = ("RESOURCE_EXHAUSTED", "Out of memory", "out of memory")


def on_cpu():
    return os.environ.get("JAX_PLATFORMS") == "cpu"


def gpu_gb():
    """(used, total) of the whole GPU."""
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=20)
    return tuple(float(v) / 1024 for v in r.stdout.strip().splitlines()[0].split(","))


def child(cmd, a, logfile, ok=(0,)):
    """Runs cmd under the memory guard. Returns (exit code, highest GPU total in GB or None, log text)."""
    env, peak = dict(os.environ), None
    if not on_cpu():
        used, total = gpu_gb()
        if used + a.cap_gb + 1 > a.limit_gb:
            sys.exit(f"not started: {used:.1f} GB in use + cap {a.cap_gb} + 1 > limit {a.limit_gb} GB")
        env |= dict(XLA_PYTHON_CLIENT_PREALLOCATE="false", XLA_PYTHON_CLIENT_MEM_FRACTION=f"{a.cap_gb / total:.4f}")
        peak = used
    with open(logfile, "w") as f:
        p = subprocess.Popen([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            while p.poll() is None:
                time.sleep(0.5)
                if peak is not None:
                    peak = max(peak, gpu_gb()[0])
                    if peak > a.limit_gb:
                        sys.exit(f"stopped: GPU total {peak:.1f} GB > limit {a.limit_gb} GB ({logfile})")
        finally:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
    text = Path(logfile).read_text()
    if p.returncode not in ok and not any(m in text for m in MEMORY_ERRORS):
        sys.exit(f"failed with exit code {p.returncode}: {logfile}\n{text[-3000:]}")
    return p.returncode, peak, text


def settings(a, classes=None):
    """Changes of config.toml, as the trainer's --set."""
    s = {"train.n_train": a.n_train, "train.n_members": a.members, "train.pool_size": a.pool, "train.max_rejected": 0.0}
    s |= TINY if a.tiny else {}
    if classes:
        s["train.classes"] = classes
    return s


def configs(s):
    cfg = tomllib.loads(CONFIG.read_text())
    for k, v in s.items():
        T._apply_set(cfg, f"{k}={json.dumps(v)}")
    return SetConfig(**cfg["model"]), T.TrainConfig(**cfg["train"]), B.NoiseConfig(**cfg["noise"])


def peak_gb():
    st = jax.local_devices()[0].memory_stats()
    return st["peak_bytes_in_use"] / 2**30 if st else None


# ------------------------------------------------------------------------------------------------ classes

def work_class(a):
    """Child: all sizes of one length class, smallest first. The input is a file, so no database is loaded here. One line of results per size."""
    job = json.loads(a.job)
    scfg, tcfg, _ = configs(job["settings"])
    full = dict(np.load(job["file"]))
    models = T.init_ensemble(T.set_config(scfg, 10, job["lam_range"]), tcfg.n_members, jax.random.PRNGKey(0))
    grad = T.make_grad_fn(tcfg.nll_q_cap)

    def timed(f):
        t = []
        for _ in range(a.reps + 1):
            t0 = time.perf_counter()
            r = jax.block_until_ready(f())
            t.append(time.perf_counter() - t0)
        return r, t[0], float(np.median(t[1:]))

    for size in sorted(job["sizes"]):
        b = {k: full[k][:size] for k in T.ARRAYS}
        r, first, sec = timed(lambda: T.step_gradient(grad, models, [b]))
        if not all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(r)):
            raise RuntimeError("gradient or loss not finite")
        _, _, pred = timed(lambda: T._apply(models, *(jax.numpy.asarray(b[k]) for k in T.ARRAYS[:5])))
        with open(job["result"], "a") as f:
            f.write(json.dumps(dict(size=size, grad_s=sec, first_s=first, predict_s=pred, peak_gb=peak_gb(), backend=jax.default_backend())) + "\n")


def expected(p, size, batch_size, draws=20_000):
    """Mean number of micro-batches per step of a class that holds a share p of the layouts."""
    return float(np.ceil(np.random.default_rng(0).binomial(batch_size, p, draws) / size).mean())


def classes(a, out):
    s = settings(a)
    _, tcfg, noise = configs(s)
    sizes = TINY_SIZES if a.tiny else SIZES
    db = B.Database.load(tcfg.val_data, 512)
    lay = B.Layouts.draw(db.edges, a.pool, (tcfg.seed, B.LAYOUT_STREAM))
    tops = B.class_tops([(k, max(v)) for k, v in sizes.items()], lay.n.max())
    rng, below, rows, best = np.random.default_rng(0), 0, [], []
    for (top, biggest), cand in zip(tops, sizes.values()):
        inside = np.flatnonzero((lay.n > below) & (lay.n <= top))
        p = len(inside) / len(lay.n)
        b, = B.spectra(db, lay, noise, rng, rng.integers(512, size=biggest), rng.choice(inside, biggest), [(top, biggest)], 1.0 / tcfg.batch_size)
        file = out / f"batch_{top}.npz"
        np.savez(file, **{k: b[k] for k in T.ARRAYS})
        found = []
        res = out / f"class_{top}.jsonl"
        res.write_text("")
        job = dict(settings=s, file=str(file), sizes=cand, lam_range=[db.edges[0], db.edges[-1]], result=str(res))
        code, total, _ = child([sys.executable, __file__, "work_class", "--job", json.dumps(job), "--reps", a.reps], a, out / f"class_{top}.log")
        for line in res.read_text().splitlines():
            r = json.loads(line)
            n = expected(p, r["size"], tcfg.batch_size)
            r |= dict(bins=top, share=p, fits=True, gpu_total_gb=total, per_step=n, step_s=n * r["grad_s"])
            rows.append(r)
            found.append(r)
            mem = "-" if r["peak_gb"] is None else f"{r['peak_gb']:.2f}"
            print(f"{below + 1:5d}-{top:<5d} x {r['size']:<4d} gradient {1e3 * r['grad_s']:8.1f} ms  prediction {1e3 * r['predict_s']:7.1f} ms  peak {mem} GB  "
                  f"first call {r['first_s']:.0f} s  {p:6.1%} of the spectra, {n:5.2f} per step -> {1e3 * r['step_s']:7.1f} ms", flush=True)
        if code:                                   # out of memory; anything else has stopped the script already
            size = cand[len(found)]
            print(f"{below + 1:5d}-{top:<5d} x {size:<4d} does not fit into {a.cap_gb} GB", flush=True)
            rows.append(dict(bins=top, size=size, share=p, fits=False))
        if not found:
            sys.exit(f"no size fits for {top} bins: raise --cap-gb or add smaller sizes")
        best.append(min(found, key=lambda r: r["step_s"]))
        below = top
    pick = [[r["bins"], r["size"]] for r in best]
    pick[-1][0] = max(sizes)                       # the last class goes up to the longest layout of the run's own pool
    step = sum(r["step_s"] for r in best)
    print(f"classes = {pick}; gradients {1e3 * step:.0f} ms per step", flush=True)
    (out / "classes.json").write_text(json.dumps(dict(classes=pick, gradient_s_per_step=step, cap_gb=a.cap_gb, members=a.members, tiny=a.tiny, rows=rows), indent=1))


def chosen(a, out):
    """classes.json of this OUT, if it belongs to the same kind of probe; otherwise those of the config."""
    f = out / "classes.json"
    c = json.loads(f.read_text()) if f.exists() else {}
    if c.get("tiny") == a.tiny and c.get("members") == a.members:
        return c["classes"]
    print("no classes.json for these settings: using the classes of the config", flush=True)
    return None


# ------------------------------------------------------------------------------------------------ speed

def work_speed(a):
    job = json.loads(a.job)
    scfg, tcfg, noise = configs(job["settings"])
    tdb, vdb = B.Database.load(tcfg.train_data, tcfg.n_train), B.Database.load(tcfg.val_data, tcfg.n_val)
    scfg = T.set_config(scfg, len(tdb.names), (tdb.edges[0], tdb.edges[-1]))
    lay = B.Layouts.draw(tdb.edges, tcfg.pool_size, (tcfg.seed, B.LAYOUT_STREAM))
    steps = B.Steps(tdb, lay, noise, B.class_tops(tcfg.classes, lay.n.max()), tcfg.batch_size, tcfg.seed, 0, tcfg.n_train)
    val = B.fixed_set(vdb, tcfg.n_val, T.VAL_SEED, noise, tcfg.classes)
    models = T.init_ensemble(scfg, tcfg.n_members, jax.random.PRNGKey(tcfg.seed))
    opt = T.optax.adamw(T.schedule(tcfg), weight_decay=tcfg.weight_decay)
    ema = T.eqx.filter(models, T.eqx.is_inexact_array)
    state = opt.init(ema)
    grad, apply = T.make_grad_fn(tcfg.nll_q_cap), T.make_apply_fn(opt, tcfg.grad_clip, tcfg.ema_decay)
    feed = T.Prefetch(lambda i: steps.step(1 + i))
    wait, total, rejected, gmax, losses = [], [], 0, 0.0, []
    try:
        for _ in range(a.warm + a.steps):
            t0 = time.perf_counter()
            micro = next(feed)
            t1 = time.perf_counter()
            g, loss = T.step_gradient(grad, models, micro)
            models, state, ema, gnorm, ok = jax.block_until_ready(apply(models, state, ema, g, loss))
            total.append(time.perf_counter() - t0)
            wait.append(t1 - t0)
            rejected += int((~np.asarray(ok)).sum())
            gmax = max(gmax, float(np.max(np.asarray(gnorm))))
            losses.append(float(np.mean(np.asarray(loss))))
    finally:
        feed.close()
    train_peak, ev = peak_gb(), []
    for _ in range(2):                             # the first one compiles
        t0 = time.perf_counter()
        r = T.score(models, val)
        ev.append(time.perf_counter() - t0)
    Path(job["result"]).write_text(json.dumps(dict(
        step_s=float(np.mean(total[a.warm:])), step_s_median=float(np.median(total[a.warm:])), wait_s=float(np.mean(wait[a.warm:])), warm_s=sum(total[:a.warm]),
        score_s=ev[1], score_first_s=ev[0], rejected=rejected, grad_max=gmax, loss_first=losses[0], loss_last=losses[-1], nll_val=r["nll"], peak_train_gb=train_peak,
        peak_gb=peak_gb(), classes=tcfg.classes, planned_steps=tcfg.steps, eval_every=tcfg.eval_every, backend=jax.default_backend())))


def speed(a, out):
    res = out / "speed.json"
    res.unlink(missing_ok=True)
    job = dict(settings=settings(a, chosen(a, out)), result=str(res))
    code, total, _ = child([sys.executable, __file__, "work_speed", "--job", json.dumps(job), "--steps", a.steps, "--warm", a.warm], a, out / "speed.log")
    if code:
        sys.exit(f"speed: does not fit into {a.cap_gb} GB ({out / 'speed.log'})")
    r = json.loads(res.read_text())
    evaluation = 4 * r["score_s"]                  # raw and EMA weights, validation and training planets
    r |= dict(gpu_total_gb=total, evaluation_s=evaluation)
    r["hours"] = {n: (n * r["step_s"] + n / r["eval_every"] * evaluation) / 3600 for n in (25_000, 50_000, r["planned_steps"])}
    res.write_text(json.dumps(r, indent=1))
    mem = "" if r["peak_gb"] is None else f"; peak {r['peak_gb']:.2f} GB, GPU total {total:.1f} GB"
    print(f"step {1e3 * r['step_s']:.0f} ms (median {1e3 * r['step_s_median']:.0f}, waiting for data {1e3 * r['wait_s']:.0f}); evaluation {evaluation:.0f} s{mem}")
    print(f"loss {r['loss_first']:.2f} -> {r['loss_last']:.2f}; largest gradient norm {r['grad_max']:.3g}; rejected updates {r['rejected']}")
    print("run time: " + ", ".join(f"{n} steps {h:.1f} h" for n, h in r["hours"].items()), flush=True)
    if r["rejected"]:
        sys.exit("rejected updates: not allowed in the probe")


# ------------------------------------------------------------------------------------------------ resume

def arrays(run):
    st = json.loads((run / "ckpt/state.json").read_text())
    out, f = [], run / f"ckpt/state_{st['step']}.eqx"
    with f.open("rb") as h:                        # an .eqx file is a row of .npy files
        while h.tell() < f.stat().st_size:
            out.append(np.load(h))
    return st["step"], out


def compare(x, y):
    (s, a), (t, b) = arrays(x), arrays(y)
    if s != t or len(a) != len(b):
        sys.exit(f"{x} and {y} are not at the same step")
    rel = [float(np.abs(p.astype(float) - q).max() / max(np.abs(p).max(), 1e-30)) for p, q in zip(a, b) if p.size]
    nll = [json.loads((r / "history.jsonl").read_text().splitlines()[-1])["val"]["nll"] for r in (x, y)]
    return dict(step=s, equal=all(np.array_equal(p, q) for p, q in zip(a, b)), largest_relative_difference=max(rel), nll_val=nll)


def resume(a, out):
    n = a.resume_steps                             # evaluation every n steps, runs of 2 n, the stop halfway between two evaluations
    s = settings(a, chosen(a, out)) | {"train.eval_every": n, "train.checkpoint_every": 0}
    base = [sys.executable, "-m", "source_jax.platon_sim.train", "--config", CONFIG] + [v for k, w in s.items() for v in ("--set", f"{k}={json.dumps(w)}")]
    runs = {k: out / f"resume_{k}" for k in ("run", "again", "stopped")}
    for r in runs.values():
        shutil.rmtree(r, ignore_errors=True)
    for name, stop, extra in (("run", 2 * n, []), ("again", 2 * n, []), ("stopped", n + n // 2, []), ("stopped", 2 * n, ["--resume"])):
        code, _, _ = child([*base, "--out", runs[name], "--stop-at", stop, *extra], a, out / f"resume_{name}{'_2' if extra else ''}.log", ok=(3,))
        if code != 3:
            sys.exit(f"resume: does not fit into {a.cap_gb} GB")
    r = dict(same_run_twice=compare(runs["run"], runs["again"]), stopped_and_resumed=compare(runs["run"], runs["stopped"]))
    (out / "resume.json").write_text(json.dumps(r, indent=1))
    for k, v in r.items():
        print(f"{k}: {'bit for bit equal' if v['equal'] else 'DIFFERENT'} after {v['step']} steps (largest relative difference {v['largest_relative_difference']:.1e}, nll_val {v['nll_val']})")
    if not all(v["equal"] for v in r.values()):
        sys.exit("Reproducibility/resume check failed")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("classes", "speed", "resume", "all", "work_class", "work_speed"))
    p.add_argument("--out", type=Path, default=HERE / "out_probe")
    p.add_argument("--cap-gb", type=float, default=4.0)
    p.add_argument("--limit-gb", type=float, default=20.0)
    p.add_argument("--members", type=int, default=1)
    p.add_argument("--n-train", type=int, default=10_000, help="planets in memory; the run itself has 300,000 (15 GB RAM)")
    p.add_argument("--pool", type=int, default=100_000, help="layouts")
    p.add_argument("--reps", type=int, default=10)
    p.add_argument("--warm", type=int, default=20)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--resume-steps", type=int, default=40)
    p.add_argument("--tiny", action="store_true", help="small network and batches, to test this script")
    p.add_argument("--job")
    a = p.parse_args()
    if a.what.startswith("work_"):
        return {"work_class": work_class, "work_speed": work_speed}[a.what](a)
    if a.tiny:
        a.n_train, a.pool, a.reps, a.warm, a.steps, a.resume_steps = 100, 500, 2, 2, 6, 4
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for name, f in dict(classes=classes, speed=speed, resume=resume).items():
        if a.what in (name, "all"):
            print(f"--- {name}", flush=True)
            f(a, a.out)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
