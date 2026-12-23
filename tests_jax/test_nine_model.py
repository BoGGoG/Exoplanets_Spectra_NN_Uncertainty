"""Slice 019: padding (P1), signed normalization (P2), densities (P5)."""

import warnings
from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import multivariate_normal, norm

from source_jax.binning.model import DeepSetsGaussian, gaussian_nll
from source_jax.platon_sim import batches as B
from source_jax.platon_sim import density, testsets
from source_jax.platon_sim import train as T

from . import nine

NOISE = B.NoiseConfig()


def leaves(t):
    return [np.asarray(a) for a in jax.tree_util.tree_leaves(eqx.filter(t, eqx.is_inexact_array))]


@eqx.filter_jit
def value_and_grad(model, spec):
    return eqx.filter_value_and_grad(lambda m: gaussian_nll(*m(*spec), jnp.zeros(10)))(model)


def network(encoder, **kw):
    return DeepSetsGaussian(nine.model_config(encoder, **kw), key=jax.random.PRNGKey(0))


def same(a, b, tol=1e-4):
    assert np.isfinite(a[0]) and abs(a[0] - b[0]) <= tol * max(1, abs(b[0]))
    size = max(np.abs(y).max() for y in leaves(b[1]))
    for x, y in zip(leaves(a[1]), leaves(b[1])):
        np.testing.assert_allclose(x, y, atol=tol * size, rtol=0)


@pytest.mark.parametrize("encoder", nine.ENCODERS)
def test_p1_padding(encoder, tmp_path):
    """Files of the test sets (padded with 0), padding with NaN, and training batches: loss and gradient as without padding."""
    model, db = network(encoder), nine.database(8)
    lay = B.Layouts.draw(db.edges, 40, (5,))
    idx = np.array([np.flatnonzero(lay.n == n)[0] for n in np.unique(lay.n[(lay.n > 3) & (lay.n < 60)])[:3]])
    cut = [slice(lay.start[i], lay.start[i + 1]) for i in idx]
    lo, hi = [db.edges[lay.ia[c]] for c in cut], [db.edges[lay.ib[c]] for c in cut]
    y = [0.01 * (1 + 0.05 * np.sin(5 * np.log(a))) for a in lo]
    k = len(idx)
    planets = dict(theta=db.theta[:k], rp=np.ones(k), mp=np.ones(k), rs=np.ones(k))
    testsets.write(tmp_path, "x", planets, np.arange(k), lo, hi, y, np.zeros(sum(map(len, lo))), {})
    d, _ = testsets.read(tmp_path / "x", level=30)
    m = d["mask"]
    assert not m.all() and (d["hi"][~m] == 0).all()
    for i in range(k - 1):
        spec = [jnp.asarray(d[q][i], jnp.float32) for q in ("lo", "hi", "y", "sigma")] + [jnp.asarray(m[i])]
        ref = value_and_grad(model, [a[:m[i].sum()] for a in spec])
        same(value_and_grad(model, spec), ref)
        same(value_and_grad(model, [jnp.where(m[i], a, jnp.nan) for a in spec[:4]] + spec[4:]), ref)
    b = B.spectra(db, lay, NOISE, np.random.default_rng(0), np.arange(6), np.flatnonzero(lay.n < 60)[:6], [(64, 8)], 1 / 6)[0]
    for i in range(3):
        spec = [jnp.asarray(b[q][i]) for q in ("lo", "hi", "y", "sigma", "mask")]
        same(value_and_grad(model, [jnp.where(spec[4], a, jnp.nan) for a in spec[:4]] + spec[4:]), value_and_grad(model, [a[:b["mask"][i].sum()] for a in spec]))


def spectrum(n=24, c=0.01, seed=0):
    rng = np.random.default_rng(seed)
    e = np.geomspace(0.6, 5.0, n + 1)
    s = np.full(n, 0.01 * abs(c) + 1e-6)
    return e[:-1], e[1:], c * (1 + 0.05 * np.sin(3 * np.log(e[:-1]))) + s * rng.standard_normal(n), s


def special():
    lo, hi, y, s = spectrum()
    zero = y - np.average(y, weights=np.log(hi / lo))
    noisy = spectrum(c=28e-6)
    big = 500e-6 * np.exp(np.linspace(-2.3, 2.3, 24))
    return {"negative": (lo, hi, -y, s), "zero": (lo, hi, zero, s), "exact_zero": (lo, hi, 0 * y, s), "one_bin": tuple(a[:1] for a in (lo, hi, y, s)),
            "one_negative_bin": (lo[:1], hi[:1], -y[:1], s[:1]), "flat": (lo, hi, 0 * y + 0.01, s), "small_planet": (*noisy[:2], noisy[2] + big * np.random.default_rng(1).standard_normal(24), big)}


@pytest.mark.parametrize("encoder", nine.ENCODERS)
def test_p2_special_spectra(encoder):
    model = network(encoder)
    for name, spec in special().items():
        spec = [jnp.asarray(a, jnp.float32) for a in spec] + [jnp.ones(len(spec[0]), bool)]
        v, g = value_and_grad(model, spec)
        assert np.isfinite(v) and all(np.isfinite(a).all() for a in leaves(g)), name
        t, _ = model._tokens_v2(*spec)
        c, A = model.signed_moments(*spec[:3], spec[4])
        np.testing.assert_allclose(c + A * t[:, 2], spec[2], atol=2e-6 * float(jnp.abs(spec[2]).max() + A), err_msg=name)
    lo, hi, y, s = (jnp.asarray(a, jnp.float32) for a in spectrum())
    ones = jnp.ones(24, bool)
    assert np.abs(np.asarray(model(lo, hi, y, s, ones)[0] - model(lo, hi, y - 0.02, s, ones)[0])).max() > 1e-4   # same shape, c -> about -c


def test_p2_tokens_as_before_and_options():
    """Ordinary spectra: the bin tokens of the slice 012 normalization. Wrong combinations are refused; no valid bin: NaN, not a silent number."""
    new = network("settransformer")
    old = DeepSetsGaussian(replace(new.cfg, signed_norm=False), key=jax.random.PRNGKey(0))
    spec = [jnp.asarray(a, jnp.float32) for a in spectrum()] + [jnp.ones(24, bool)]
    np.testing.assert_allclose(new._tokens_v2(*spec)[0], old._tokens_v2(*spec)[0], atol=1e-3)
    assert not np.isfinite(new(*spec[:4], jnp.zeros(24, bool))[0]).any()
    for bad in (dict(encoder="flat"), dict(snr_sigma=False)):
        with pytest.raises(ValueError, match="signed_norm"):
            DeepSetsGaussian(replace(nine.model_config(), **bad), key=jax.random.PRNGKey(0))


def test_p5_densities():
    rng = np.random.default_rng(0)
    side = np.sqrt(3)                                                        # the prior cube is |z| < sqrt(3)
    for d, n in ((1, 4001), (2, 401)):                                       # integral over u of the density per unit cube
        L = 0.15 * np.tril(rng.normal(size=(2, 1, d, d)), -1) + 0.2 * np.eye(d)
        mu = rng.uniform(-0.4, 0.4, (2, 1, d))
        g = np.linspace(0, 1, n)
        w = np.full(n, g[1]); w[[0, -1]] /= 2
        z = np.stack(np.meshgrid(*[2 * side * (g - 0.5)] * d, indexing="ij"), -1).reshape(-1, d)
        W = np.prod(np.stack(np.meshgrid(*[w] * d, indexing="ij"), -1).reshape(-1, d), 1)
        assert abs(W @ np.exp(density.log_prob(np.repeat(mu, len(z), 1), np.repeat(L, len(z), 1), z)) - 1) < 1e-3
    d, n = 10, 50
    L = np.tril(rng.normal(0, 0.2, (1, n, d, d)), -1) + np.eye(d) * rng.uniform(0.1, 1, (1, n, d, 1))
    mu, z = rng.normal(size=(1, n, d)), rng.normal(size=(n, d))
    one = density.log_prob(mu, L, z)
    ref = np.array([multivariate_normal(mu[0, i], L[0, i] @ L[0, i].T).logpdf(z[i]) for i in range(n)]) + d * np.log(np.sqrt(12))
    np.testing.assert_allclose(one, ref, atol=1e-6)
    np.testing.assert_allclose(density.log_prob(np.repeat(mu, 3, 0), np.repeat(L, 3, 0), z), one, atol=1e-10)
    np.testing.assert_allclose(density.log_prob_matched(mu, L, z), one, atol=1e-6)
    np.testing.assert_allclose([-float(gaussian_nll(*(jnp.asarray(a[0, 0]) for a in (mu, L)), jnp.asarray(z[0])) + density.constant(d))], one[:1], rtol=1e-4)
    two = np.concatenate([mu, mu + 3]), np.concatenate([L, L])                # separated members: direct sum
    near = mu[0] + 1.5 + 0.1 * rng.normal(size=(n, d))                        # between the members, so that both densities are representable
    direct = np.log(sum(np.exp(200 + density.log_prob(two[0][k:k + 1], two[1][k:k + 1], near)) for k in range(2)) / 2) - 200
    ok = np.isfinite(direct)
    assert ok.sum() > 20
    np.testing.assert_allclose(density.log_prob(*two, near)[ok], direct[ok], atol=1e-8)
    m1, L1 = np.array([[[-1.0]], [[2.0]]]), np.array([[[[0.3]]], [[[0.5]]]])   # samples against the density
    x = np.sort(density.sample(rng, m1, L1, 200_000)[:, 0, 0])
    cdf = 0.5 * norm.cdf(x, -1, 0.3) + 0.5 * norm.cdf(x, 2, 0.5)
    assert np.abs(cdf - np.arange(len(x)) / len(x)).max() < 1.7 / np.sqrt(len(x))


def test_p5_scores():
    """nll_val and nll_train come from one function; the cap changes loss_opt only."""
    db = nine.database(30)
    micro = B.fixed_set(db, 30, 7, NOISE, ((64, 8), (2048, 4)))
    models = T.init_ensemble(nine.model_config("deepsets"), 2, jax.random.PRNGKey(0))
    a, b = T.score(models, micro), T.score(models, B.fixed_set(db, 30, 7, NOISE, ((64, 8), (2048, 4))))
    assert a == b and a["error"] > 0 and a["nll_plain"] is not None and a["nll_shaped"] is not None
    far = [m | dict(z=m["z"] + np.float32(100) * (m["rows"] == 0)[:, None]) for m in micro]
    capped, free = (np.asarray(T.step_gradient(T.make_grad_fn(q), models, far)[1]) for q in (50.0, 0.0))
    assert T.score(models, far)["q_above_50"] > 0 and (free > capped + 10).all()
    np.testing.assert_allclose(free, T.score(models, far)["nll_members"], rtol=1e-4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        broken = eqx.tree_at(lambda m: m.rho.layers[0].weight, models, models.rho.layers[0].weight.at[1].set(jnp.nan))
        s = T.score(broken, micro)
    assert np.isfinite(s["nll_members"][0]) and not np.isfinite(s["nll_members"][1]) and not np.isfinite(s["nll"])
