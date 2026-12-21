"""Slice 017, step 6: time per spectrum and memory of PLATON 7. One configuration per process:  bench.py <name>   (list: bench.py list)
Appends a JSON line to out/results.jsonl. Times: after warm-up, block_until_ready, median of the repeats; new planets in every repeat."""
import json, os, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from source_jax.platon_sim import single as S

FULL, OURS = (0.2001, 29.99), (0.5, 7.8)
A = lambda **k: dict(kind="public", **k); B = lambda **k: dict(kind="batched", **k)  # noqa: E731
CONF = {
    "public_ariel": A(), "public_ours": A(grid=OURS), "public_full": A(grid=FULL), "public_ours_14gases": A(grid=OURS, gases=14),
    "public_ours_tp": A(grid=OURS, tp=True), "public_ours_partcloud": A(grid=OURS, cloud=True),
    **{f"map_ariel_{b}": B(b=b) for b in (1, 8, 32, 128, 512)}, "map_ours_128": B(b=128, grid=OURS), "map_ours_tp_128": B(b=128, grid=OURS, tp=True),
    "map_ours_14gases_128": B(b=128, grid=OURS, gases=14), "map_full_128": B(b=128, grid=FULL),
    **{f"map_ours_R{20000 // d}_128": B(b=128, grid=OURS, down=d) for d in (2, 4)},
    **{f"vmap_ariel_{b}": B(b=b, mode="vmap") for b in (1, 2, 4, 8, 16)},
    "generator011_ariel_512": dict(kind="gen", b=512)}


def planets(rng, b, tp):
    t = rng.uniform(300, 2500, b)
    if tp: t = t[:, None] * np.linspace(.8, 1.2, S.N_LAYERS)
    return t, rng.uniform([-9, -9, -9, -6, -9], [-3, -4, -3, -3, -4], (b, 5)), rng.uniform(.8, 1.5, b), rng.uniform(.5, 2, b), rng.uniform(.7, 1.5, b)


def main(name):
    c = CONF[name]; rng = np.random.default_rng(0); b, tp, g = c.get("b", 1), c.get("tp", False), c.get("grid")
    import jax
    z = np.load("data/abc/abc_level1.npz"); lo, hi = z["lam"][0] - z["width"][0] / 2, z["lam"][0] + z["width"][0] / 2
    t0 = time.perf_counter(); n_lam = None
    if c["kind"] == "gen":
        import jax.numpy as jnp
        from source_jax.atmo import generator as G
        gen = G.make(); L, H = (jnp.broadcast_to(jnp.asarray(np.clip(x, .5, 7.8), jnp.float32), (b, 52)) for x in (lo, hi)); m = jnp.ones((b, 52), bool)
        f = lambda i: G.simulate(jax.random.PRNGKey(i), gen, L, H, m)["mu"].block_until_ready()  # noqa: E731
    else:
        from platon._atmosphere_solver import DEFAULT_OPACITIES
        from source_jax.platon_sim import forward as F
        ops = DEFAULT_OPACITIES if c.get("gases") == 14 else S.GASES
        calc = S.make_calculator(lo, hi) if g is None else F.range_calculator(*g, include_opacities=ops, downsample=c.get("down", 1))
        n_lam = int(calc.atm.N_lambda)
        if c["kind"] == "public":
            from platon.TP_profile import Profile
            p = np.geomspace(S.P_TOP, S.P_BOTTOM, S.N_LAYERS)
            def f(i):
                t, x, rp, mp, rs = planets(rng, 1, tp); nm, v = S.mixing_ratios(x[0])
                kw = dict(cloud_fraction=.5, cloudtop_pressure=1e3) if c.get("cloud") else {}
                calc.compute_depths(Profile(p, np.broadcast_to(t[0], (S.N_LAYERS,))), rs[0] * S.R_SUN, mp[0] * S.M_JUP, rp[0] * S.R_JUP, logZ=None, CO_ratio=None, gases=nm, vmrs=v, **kw)
        else:
            model = F.make(calc=calc, isothermal=not tp)
            if g is not None: model = F.unbinned(model, calc)
            f = lambda i: F.depths(model, *planets(rng, b, tp), mode=c.get("mode", "map"))[0].block_until_ready()  # noqa: E731
    t1 = time.perf_counter(); f(0); t2 = time.perf_counter(); f(1)
    n = 2 if jax.default_backend() == "cpu" else max(5, min(100, 400 // b)); ts = []
    for i in range(n):
        s = time.perf_counter(); f(2 + i); ts.append(time.perf_counter() - s)
    mem = jax.devices()[0].memory_stats() or {}
    r = dict(name=name, backend=jax.default_backend(), batch=b, n_lambda=n_lam, ms_per_spectrum=1e3 * np.median(ts) / b, ms_p90=1e3 * np.quantile(ts, .9) / b,
             repeats=n, load_s=t1 - t0, first_call_s=t2 - t1, peak_gb=mem.get("peak_bytes_in_use", 0) / 1e9, jax=jax.__version__)
    print(json.dumps(r)); (Path(__file__).parent / "out" / "results.jsonl").open("a").write(json.dumps(r) + "\n")


if __name__ == "__main__":
    print("\n".join(CONF)) if sys.argv[1] == "list" else main(sys.argv[1])
