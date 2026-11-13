"""fKDE repulsion: gradient form, bandwidth, permutation invariance, direction."""

import jax
import jax.numpy as jnp
import numpy as np

from source_jax.repulsion import (
    median_bandwidth,
    pairwise_sq_dists,
    repulsion_features,
    repulsion_term,
)


def _f(m=5, d=12, seed=0):
    return jax.random.normal(jax.random.PRNGKey(seed), (m, d))


def test_pairwise_sq_dists_and_finite_grad_at_zero():
    f = _f()
    d2 = pairwise_sq_dists(f, f)
    ref = ((np.asarray(f)[:, None] - np.asarray(f)[None]) ** 2).sum(-1)
    np.testing.assert_allclose(d2, ref, rtol=1e-5, atol=1e-5)
    g = jax.grad(lambda f: repulsion_term(f, h=1.0)[0])(jnp.zeros((3, 4)))
    assert np.isfinite(np.asarray(g)).all()


def test_median_bandwidth():
    f = _f(m=6)
    d2 = np.asarray(pairwise_sq_dists(f, f))
    off = d2[~np.eye(6, dtype=bool)]
    np.testing.assert_allclose(median_bandwidth(jnp.asarray(d2)), np.median(off) / np.log(6), rtol=1e-6)


def test_gradient_equals_kde_wgd_update():
    """d/df_i of the loss = sum_j grad_{f_i} k(f_i, f_j) / sum_j k(f_i, f_j) (D'Angelo Eq. for fKDE)."""
    f, h = _f(), 3.0
    g = np.asarray(jax.grad(lambda f: repulsion_term(f, h=h)[0])(f))
    fn = np.asarray(f)
    diff = fn[:, None] - fn[None]  # f_i - f_j
    k = np.exp(-(diff**2).sum(-1) / h)
    grad_k = -2.0 / h * diff * k[..., None]  # d k(f_i, f_j) / d f_i
    ref = grad_k.sum(1) / k.sum(1, keepdims=True)
    np.testing.assert_allclose(g, ref, rtol=1e-4, atol=1e-6)


def test_permutation_invariance():
    f = _f()
    p = np.array([3, 0, 4, 1, 2])
    v, h = repulsion_term(f)
    vp, hp = repulsion_term(f[p])
    np.testing.assert_allclose(v, vp, rtol=1e-6)
    np.testing.assert_allclose(h, hp, rtol=1e-6)
    g = jax.grad(lambda f: repulsion_term(f)[0])(f)
    gp = jax.grad(lambda f: repulsion_term(f)[0])(f[p])
    np.testing.assert_allclose(g[p], gp, rtol=1e-5, atol=1e-7)


def test_gradient_descent_pushes_close_members_apart():
    f = jnp.array([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0]])
    g = jax.grad(lambda f: repulsion_term(f)[0])(f)
    f_new = f - 0.1 * g
    d_before = jnp.linalg.norm(f[0] - f[1])
    d_after = jnp.linalg.norm(f_new[0] - f_new[1])
    assert d_after > d_before


def test_single_member_and_features():
    v, _ = repulsion_term(_f(m=1))
    assert float(v) == 0.0
    mu = jnp.ones((3, 4, 6))
    s2 = jnp.ones((3, 4, 6))
    y = jnp.zeros((4, 6))
    assert repulsion_features(mu, s2, y, "mu").shape == (3, 24)
    assert repulsion_features(mu, s2, y, "mu_logs2").shape == (3, 48)
    assert repulsion_features(mu, s2, y, "loglik").shape == (3, 24)
