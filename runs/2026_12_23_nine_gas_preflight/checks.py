"""Slice 019: checks of the seven points of the independent plan review (2026-12-23). CPU only, no training, no new retrievals.
Data: synthetic spectra, validation planets, checkpoints of slice 012, and only the three D sets the plan had already used (never D_random_snapped).
    JAX_PLATFORMS=cpu NUMBA_NUM_THREADS=4 PYTHONPATH=. nice $JPY runs/2026_12_23_nine_gas_preflight/checks.py [1 2 ...]"""
import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from scipy.special import logsumexp, ndtr
from scipy.stats import multivariate_normal

from source_jax.atmo import train as AT
from source_jax.binning import model as BM
from source_jax.binning import train0a as T0
from source_jax.binning.model import DeepSetsGaussian, SetConfig, gaussian_nll
from source_jax.platon_sim import generate, loader, testsets

RUNS = Path(__file__).resolve().parents[1]
MAIN = RUNS.parents[1] / "Exoplanets_Marco/runs"
D = RUNS / "2026_12_22_nine_gas_retrievals/out"
DEV = ("D_ariel", "D_nirspec_prism", "D_soss_g395h_lrs")
CFG = SetConfig(d_out=10, y_mode="relative", lam_min=0.2, lam_max=29.01, head="bounded", min_diag=1e-3, precision_feats=True,
                c_weighted=True, amp_norm=True, snr_sigma=True, encoder="settransformer", d_model=32, n_heads=4, n_layers=2, phi_width=32,
                phi_depth=1, code_dim=16, rho_width=32, rho_depth=1)


def finite(tree):
    return all(bool(jnp.isfinite(a).all()) for a in jax.tree_util.tree_leaves(eqx.filter(tree, eqx.is_inexact_array)))


def spectrum(n, seed, c=0.01):
    rng = np.random.default_rng(seed)
    e = np.geomspace(0.6, 5.0, n + 1)
    lo, hi = e[:-1], e[1:]
    y = c * (1 + 0.05 * np.sin(3 * np.log(lo) + seed))
    s = np.full(n, 0.02 * abs(c))
    return lo, hi, y + s * rng.standard_normal(n), s


# ------------------------------------------------------------------------------------------------ 1
def check1():
    print("\n1. PADDING: testsets.write -> testsets.read (zero padding) -> model")
    sp = [spectrum(n, i) for i, n in enumerate((9, 14))]
    with tempfile.TemporaryDirectory() as t:
        pl = dict(theta=np.zeros((2, 10)), rp=np.ones(2), mp=np.ones(2), rs=np.ones(2))
        testsets.write(t, "x", pl, np.arange(2), [s[0] for s in sp], [s[1] for s in sp], [s[2] for s in sp], np.zeros(23), {})
        d, _ = testsets.read(Path(t) / "x", level=30)
    m = d["mask"][0]
    print("   padded values from read: lo, hi, sigma =", d["lo"][0][~m][0], d["hi"][0][~m][0], d["sigma"][0][~m][0])
    z = jnp.zeros(10)
    arr = lambda *a: [jnp.asarray(v, jnp.float32) for v in a]                                                          # noqa: E731
    raw = arr(d["lo"][0], d["hi"][0], d["y"][0], d["sigma"][0]) + [jnp.asarray(m)]
    cut = [a[:9] for a in raw]
    w = jnp.asarray(m)
    safe = [jnp.where(w, raw[0], 1.0), jnp.where(w, raw[1], 2.0), jnp.where(w, raw[2], 0.0), jnp.where(w, raw[3], 1.0), w]
    for enc in ("settransformer", "deepsets", "gru"):
        mod = DeepSetsGaussian(replace(CFG, encoder=enc), key=jax.random.PRNGKey(0))
        f = lambda mm, a: gaussian_nll(*mm(*a), z)                                                                      # noqa: E731
        ref, gref = eqx.filter_value_and_grad(f)(mod, cut)
        for name, a in (("zero padding", raw), ("safe values", safe)):
            v, g = eqx.filter_value_and_grad(f)(mod, a)
            dg = np.max([float(jnp.abs(x - y).max()) for x, y in zip(jax.tree_util.tree_leaves(eqx.filter(g, eqx.is_inexact_array)),
                                                                jax.tree_util.tree_leaves(eqx.filter(gref, eqx.is_inexact_array)))])
            print(f"   {enc:14s} {name:12s}: loss finite {bool(jnp.isfinite(v))}, gradient finite {finite(g)}, |loss - unpadded| {abs(float(v - ref)):.1e}, max |grad - unpadded| {dg:.1e}")


# ------------------------------------------------------------------------------------------------ 2
def signed_norm(lo, hi, y, sigma, mask, c_ref=1e-5, a_abs=1e-7):
    """Proposal: finite for any sign of the mean depth c, no division by c. A = sqrt(width-weighted var(y) + (1e-3 c)^2 + a_abs^2);
    tokens (y - c) / A and ln(sigma / A); per spectrum asinh(c / (2 c_ref)) (= ln(c / c_ref) for c >> c_ref) and ln A. y = c + A * token."""
    w = jnp.where(mask, jnp.log(hi / lo), 0.0)
    c = jnp.sum(w * y) / jnp.sum(w)
    A = jnp.sqrt(jnp.sum(w * jnp.where(mask, y - c, 0.0) ** 2) / jnp.sum(w) + (BM.S_FLOOR * c) ** 2 + a_abs**2)
    return jnp.where(mask, (y - c) / A, 0.0), jnp.log(sigma / A), jnp.arcsinh(c / (2 * c_ref)), jnp.log(A), c, A


def check2(passes=6):
    print("\n2. MEAN DEPTH c <= 0")
    d, meta = generate.load(RUNS / "2026_12_21_nine_gas_database/out/val", unpack=False)
    edges, N = np.array(meta["edges_um"]), len(d["offset"])
    rng = np.random.default_rng(5)
    c0, plain, both = np.zeros((3, passes * N))
    for p in range(passes):
        for i, (a, b) in enumerate(testsets.random_layouts(N, seed=91000 + p)):
            ia, ib = loader.snap(edges, a, b)
            lo, hi = edges[ia], edges[ib]
            y = loader.bin_cpu(d["depth"], d["offset"], d["step"], np.array([i]), edges, ia[None], ib[None], np.array([len(ia)]))[0].astype(float)
            w = np.log(hi / lo); w /= w.sum()
            s = testsets.sigma(lo, hi, 1.0)
            u = 2 * np.log((lo + hi) / 2 / 0.2) / np.log(29.01 / 0.2) - 1
            g = np.polynomial.legendre.legvander(u, 4)[:, 1:] @ (rng.uniform(0, 1) * rng.standard_normal(4))
            g = np.clip(g - w @ g, -np.log(10), np.log(10))
            s2 = s * np.exp(g) * 10 ** (10 ** rng.uniform(np.log10(0.02), np.log10(0.15)) * rng.standard_normal(len(w)))
            k = p * N + i
            c0[k], plain[k], both[k] = w @ y, np.sqrt((w**2) @ s**2), np.sqrt((w**2) @ s2**2)
    print(f"   {passes * N} (validation planet, layout) pairs; P(c <= 0) = Phi(-c0 / sd(c)) averaged over ln L, so no counting noise from the draws")
    print("   smallest noise-free mean depths (ppm):", np.round(np.sort(c0)[:4] * 1e6, 2).tolist())

    def rate(sd, lmax):
        L = np.geomspace(5, lmax, 120)
        return np.mean([ndtr(-c0 / (sd * v)) for v in L], 0), np.mean([c0 / (sd * v) < 3 for v in L])

    r200, r500, t500 = rate(plain, 200), rate(plain, 500), rate(both, 500)
    mix = 0.5 * r500[0] + 0.5 * t500[0]
    for name, q, near in (("5-200 ppm, plain rule (the reviewer's)", *r200), ("5-500 ppm, plain rule", *r500), ("5-500 ppm, curve + scatter", *t500),
                          ("5-500 ppm, half / half (the decided recipe)", mix, 0.5 * (r500[1] + t500[1]))):
        boot = np.std([q.reshape(passes, N)[:, rng.integers(N, size=N)].mean() for _ in range(300)])
        print(f"   {name:45s} {q.mean() * 1e6:7.1f} +- {boot * 1e6:5.1f} per million; batches of 512 hit {1 - np.exp(-512 * q.mean()):6.2%}; c0 < 3 sd(c): {near:.2e}")
    print(f"   planets with noise-free c0 < 100 ppm: {(c0 < 1e-4).mean():.2%} of the pairs, {mix[c0 < 1e-4].sum() / mix.sum():.0%} of the risk")
    lo, hi, y, s = spectrum(20, 1, 1e-4)
    mod = DeepSetsGaussian(CFG, key=jax.random.PRNGKey(0))
    batch = []
    for shift in (0.0, 0.0, 0.0, -2e-4):
        batch.append([jnp.asarray(v, jnp.float32) for v in (lo, hi, y + shift, s)] + [jnp.ones(20, bool)])
    b = [jnp.stack(v) for v in zip(*batch)]
    f = lambda m: jax.vmap(lambda *a: gaussian_nll(*m(*a), jnp.zeros(10)))(*b)                                          # noqa: E731
    print("   today's model, batch of 4, the last with c < 0: losses finite", np.isfinite(np.asarray(f(mod))).tolist(),
          "; gradient of the batch mean finite:", finite(eqx.filter_grad(lambda m: f(m).mean())(mod)))
    ok = [a[0] for a in b]
    t_old, ex = mod._tokens_v2(*ok)
    v, e, ac, lnA, c, A = signed_norm(*ok)
    print(f"   proposal vs today on a normal spectrum (100 ppm): max |shape token diff| {float(jnp.abs(v - t_old[:, 2]).max()):.1e}, "
          f"max |error token diff| {float(jnp.abs(e - jnp.log(BM.SNR_SIGMA_REF) - t_old[:, 3]).max()):.1e}")
    for shift in (-float(c), -2e-4):
        o = [ok[0], ok[1], ok[2] + shift, ok[3], ok[4]]
        v, e, ac, lnA, c1, A1 = signed_norm(*o)
        print(f"   proposal, c = {float(c1) * 1e6:8.2f} ppm: all finite {bool(jnp.isfinite(jnp.concatenate([v, e, ac[None], lnA[None]])).all())}, "
              f"level feature {float(ac):+.2f}, depths rebuilt to {float(jnp.abs(c1 + A1 * v - o[2]).max()) * 1e6:.1e} ppm")
    one = signed_norm(*[jnp.asarray([x]) for x in (1.0, 1.5, -3e-5, 5e-4)], jnp.array([True]))
    print("   proposal, one bin, y = -30 ppm: finite", bool(jnp.isfinite(jnp.asarray([one[0][0], one[1][0], one[2], one[3]])).all()))


# ------------------------------------------------------------------------------------------------ 3
def check3():
    print("\n3. SKIPPED UPDATES: valid steps, then member 0 gets a NaN gradient (2 members, constant lr 2e-3, weight decay 1e-4, EMA 0.99)")
    models = T0.init_ensemble(CFG, 2, jax.random.PRNGKey(0))
    par = lambda m: eqx.filter(m, eqx.is_inexact_array)                                                                  # noqa: E731
    opt = optax.adamw(2e-3, weight_decay=1e-4)
    _, apply_fn = T0.make_accum_steps(opt, 100.0, 0.99)
    norm = lambda t, k: float(np.sqrt(sum(float((a[k] ** 2).sum()) for a in jax.tree_util.tree_leaves(t) if a.ndim)))     # noqa: E731
    diff = lambda a, b: jax.tree_util.tree_map(lambda x, y: x - y, a, b)                                                  # noqa: E731

    def grads(k):
        ks = iter(jax.random.split(jax.random.PRNGKey(k), 400))
        return jax.tree_util.tree_map(lambda a: 1e-2 * (1 + 0.3 * jax.random.normal(next(ks), a.shape)), par(models))

    for warm in (1, 200):
        m, st, ema = models, opt.init(par(models)), par(models)
        for k in range(warm):
            prev, (m, st, ema, _) = m, apply_fn(m, st, ema, grads(k))
        good = norm(diff(par(m), par(prev)), 0)
        bad = jax.tree_util.tree_map(lambda a: a.at[0].set(jnp.nan), grads(warm))
        m2, st2, ema2, gn = apply_fn(m, st, ema, bad)
        step0 = norm(diff(par(m2), par(m)), 0)
        print(f"   after {warm:3d} valid step(s): gnorm {np.asarray(gn).tolist()}; 'skipped' member still moves {step0 / good:.0%} of a normal step; "
              f"Adam m changed {norm(diff(st2[0].mu, st[0].mu), 0) > 0}, v changed {norm(diff(st2[0].nu, st[0].nu), 0) > 0}, EMA changed {norm(diff(ema2, ema), 0) > 0}")
        new = AT.merge_members((m2, st2, ema2), (m, st, ema), ~np.isfinite(np.asarray(gn)))
        same = lambda a, b, k: all(np.array_equal(x[k], y[k]) for x, y in zip(jax.tree_util.tree_leaves(eqx.filter(a, eqx.is_inexact_array)),  # noqa: E731
                                                                         jax.tree_util.tree_leaves(eqx.filter(b, eqx.is_inexact_array))) if x.ndim)
        print(f"     with merge_members on the finite flag: member 0 bitwise frozen {same(new, (m, st, ema), 0)}, member 1 bitwise as updated {same(new, (m2, st2, ema2), 1)}")
    h = [json.loads(q) for q in open(MAIN / "2026_12_15_noise_broad/out/st_s0/history.jsonl")]
    fs = np.array([r["frac_skipped"] for r in h])
    print(f"   real run 2026_12_15_noise_broad/st_s0: member updates 'skipped' {fs.mean():.3%} on average, worst window {fs.max():.2%}, windows with any {np.sum(fs > 0)} of {len(fs)}")


# ------------------------------------------------------------------------------------------------ 4
def check4():
    print("\n4. CHECKPOINT CONFIG")
    tc = AT.AtmoTrainConfig(n_members=2)
    lo, hi, y, s = (jnp.asarray(v, jnp.float32) for v in spectrum(20, 3))
    msk = jnp.ones(20, bool)
    with tempfile.TemporaryDirectory() as t:
        m = T0.init_ensemble(CFG, 2, jax.random.PRNGKey(0))
        opt = optax.adamw(1e-3); st = opt.init(eqx.filter(m, eqx.is_inexact_array)); ema = eqx.filter(m, eqx.is_inexact_array)
        AT._save_state(Path(t), 10, m, st, ema, np.random.default_rng(0), {}, 0.0, tc, (m, st, ema), [0, 0])
        js = json.loads((Path(t) / "ckpt/state.json").read_text())
        print("   keys in state.json:", sorted(js))
        AT._check_resume_config(js, tc)
        ref = T0.ensemble_apply(m, *(a[None] for a in (lo, hi, y, s, msk)))[0]
        for change in (dict(lam_max=7.8), dict(min_diag=1e-2), dict(offdiag_max=5.0), dict(c_weighted=False), dict(snr_sigma=False), dict(n_heads=2), dict(d_model=64)):
            like = T0.init_ensemble(replace(CFG, **change), 2, jax.random.PRNGKey(1))
            lst = opt.init(eqx.filter(like, eqx.is_inexact_array)); le = eqx.filter(like, eqx.is_inexact_array)
            try:
                got = eqx.tree_deserialise_leaves(Path(t) / "ckpt" / js["file"], (like, lst, le, (like, lst, le)))[0]
                mu, L = T0.ensemble_apply(got, *(a[None] for a in (lo, hi, y, s, msk)))
                L0 = T0.ensemble_apply(m, *(a[None] for a in (lo, hi, y, s, msk)))[1]
                print(f"   resume with {change}: loads silently; largest change of mu {float(jnp.abs(mu - ref).max()):.1e}, of L {float(jnp.abs(L - L0).max()):.1e}")
            except Exception as e:                                                                                        # noqa: BLE001
                print(f"   resume with {change}: refused by the array shapes ({type(e).__name__})")
    out = MAIN / "2026_12_12_model_improvements/out_st_s0"
    old, scfg, _ = AT.load(out)
    a = [v[None] for v in (lo, hi, y, s, msk)]
    mu0 = np.asarray(T0.ensemble_apply(old, *a)[0])
    keep = BM.LOGC_CENTRE, BM.LOGC_SCALE
    BM.LOGC_CENTRE, BM.LOGC_SCALE = -5.15, 1.64
    mu1 = np.asarray(T0.ensemble_apply(old, *a)[0])
    BM.LOGC_CENTRE, BM.LOGC_SCALE = keep
    print(f"   slice 012 checkpoint with LOGC_* set to the 019 values: loads, no warning, means move by up to {np.abs(mu1 - mu0).max():.2f} prior sd")
    print("   normalization constants in its meta.json:", [k for k in json.loads((out / 'meta.json').read_text())["set_config"] if "LOG" in k.upper() or "ref" in k] or "none")


# ------------------------------------------------------------------------------------------------ 5
def check5():
    print("\n5. HEAD CHECK: share of the fitted Gaussians outside the prior box (R_p, M_p, R_s included), and the loss if that share is cut off")
    sys.path.insert(0, str(RUNS / "2026_12_23_nine_gas_head_check"))
    import head_check as H
    from scipy.special import ndtr as Phi
    rng = np.random.default_rng(1)
    for name in DEV:
        res = {k: [] for k in ("theta", "probit", "ratio")}
        rpmp, zerr = [], []
        for i in range(100):
            r = np.load(D / name / f"planet{i}_live250_seed0.npz")
            th, w, logl, logz = r["samples"], r["weights"], r["logl"], float(r["logz"])
            zerr.append(float(r["logzerr"]) if "logzerr" in r.files else np.nan)
            keep = w > w.max() * 1e-8
            th, w, logl = th[keep], w[keep] / w[keep].sum(), logl[keep]
            logp = logl - logz - np.log(H.HIGH - H.LOW).sum()
            fold = np.random.default_rng(int(r["planet"])).random(len(th)) < 0.5
            for kind in res:
                x, lj = H.coords(th, kind)
                v = []
                for a in (fold, ~fold):
                    wa, wb = w[a] / w[a].sum(), w[~a] / w[~a].sum()
                    mu = wa @ x[a]
                    cov = (x[a] - mu).T @ ((x[a] - mu) * wa[:, None]) + 1e-9 * np.eye(13)
                    lq = multivariate_normal(mu, cov, allow_singular=True).logpdf(x[~a])
                    dr = rng.multivariate_normal(mu, cov, 20000)
                    if kind == "theta":
                        inside = ((dr > 0) & (dr < 1)).all(1)
                    elif kind == "probit":
                        inside = np.ones(len(dr), bool)
                    else:
                        rs = 0.5 + 1.5 * Phi(dr[:, 12])
                        rp, mp = rs * np.exp(dr[:, 10]), rs * np.exp(dr[:, 11])
                        inside = (rp > 0.1) & (rp < 2) & (mp > 0.01) & (mp < 5)
                    v.append((wb @ (logp[~a] - lq - lj[~a]), inside.mean()))
                v = np.array(v)
                res[kind].append((v[:, 0].mean(), 1 - v[:, 1].mean(), (v[:, 0] + np.log(v[:, 1])).mean()))
        print(f"   {name}: ln Z error (dynesty) median {np.nanmedian(zerr):.2f}")
        for kind, v in res.items():
            v = np.array(v)
            print(f"     gauss_{kind:7s} loss {v[:, 0].mean():.2f} +- {v[:, 0].std() / 10:.2f}; outside the prior mean {v[:, 1].mean():.1%}, median {np.median(v[:, 1]):.1%}, max {v[:, 1].max():.0%}; loss after cutting at the prior {v[:, 2].mean():.2f}")
    print("   flat posterior, KL-optimal Gaussian (analytic): inside +-1 sd", round(1 / np.sqrt(3), 3), "; inside +-1.645 sd", round(1.645 / np.sqrt(3), 3))
    print("   coverage of the retrievals themselves, T and gases, error = bootstrap over planets:")
    for name in DEV:
        q = np.array([np.load(D / name / f"planet{i}_live250_seed0.npz")["quantile_of_truth"][:10] for i in range(100)])
        for lev in (0.68, 0.90):
            c = (np.abs(q - 0.5) < lev / 2).mean(1)
            print(f"     {name:17s} {lev:.0%}: {c.mean():.3f} +- {np.std([c[rng.integers(100, size=100)].mean() for _ in range(1000)]):.3f}")
    dm, rs = [], []
    for i in (0, 1, 2, 8, 11):
        ms = []
        for sd in (0, 1):
            f = np.load(RUNS / f"2026_12_21_nine_gas_retrieval_timing/out/ariel_planet{i}_live250_seed{sd}.npz")
            x, w = f["samples"][:, :10], f["weights"] / f["weights"].sum()
            m = w @ x
            ms.append((m, np.sqrt(w @ (x - m) ** 2)))
        dm.append(np.abs(ms[0][0] - ms[1][0]) / ms[0][1]); rs.append(ms[1][1] / ms[0][1])
    dm, rs = np.array(dm), np.array(rs)
    print(f"   same retrieval, two sampler seeds (5 planets x 10): |difference of the means| / sd median {np.median(dm):.2f}, 90 % {np.quantile(dm, .9):.2f}, max {dm.max():.2f}; sd ratio 10-90 % {np.quantile(rs, .1):.2f}-{np.quantile(rs, .9):.2f}")


# ------------------------------------------------------------------------------------------------ 7
def check7():
    print("\n7. DENSITY SCORE: 5-member mixture density vs moment-matched Gaussian (slice 012 Set Transformer, saved predictions, its own test sets)")
    z = np.load(MAIN / "2026_12_12_model_improvements/out_dec200_st_s0/eval/arrays.npz")
    meta = json.loads((MAIN / "2026_12_12_model_improvements/out_dec200_st_s0/meta.json").read_text())
    m0, s0 = np.array(meta["prior_mean"]), np.array(meta["prior_sd"])
    for s in ("A", "ariel", "C2"):
        mu, L, t = z[f"{s}__mu"].astype(float), z[f"{s}__L"].astype(float), (z[f"{s}__theta"] - m0) / s0
        mm = AT.nll_z(t, *AT.mixture_z(mu, L))
        mem = np.stack([AT.nll_z(t, mu[k], L[k] @ np.swapaxes(L[k], -1, -2)) for k in range(len(mu))])
        mix = -(logsumexp(-mem, axis=0) - np.log(len(mu)))
        d = mm - mix
        print(f"   {s:6s} NLL members (mean) {mem.mean():+.3f}, mixture {mix.mean():+.3f}, moment-matched {mm.mean():+.3f}; per spectrum moment-matched - mixture: 1 % {np.quantile(d, .01):+.2f}, 99 % {np.quantile(d, .99):+.2f}, max {d.max():+.1f}")
    print(f"   constant left out by gaussian_nll / nll_z at 10 outputs: 5 ln 2 pi = {5 * np.log(2 * np.pi):.2f} nats; prior-sd units -> unit cube: 10 ln sqrt(12) = {10 * np.log(np.sqrt(12)):.2f} nats")


if __name__ == "__main__":
    assert jax.default_backend() == "cpu"
    which = sys.argv[1:] or list("123457")
    for k in which:
        globals()[f"check{k}"]()
        sys.stdout.flush()
