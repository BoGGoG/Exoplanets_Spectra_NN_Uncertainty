"""Slice 019: prototype of the autoregressive mixture head, tried on the 018 retrieval posteriors. CPU only; no network that reads spectra.

Ten outputs x = (theta - low) / (high - low) in [0, 1] (T, nine log X; R_p, M_p, R_s are marginalized by dropping their columns).
    q(x) = prod_i q_i(x_i | x_1 ... x_{i-1}),   q_i = w_0 * 1 + sum_k w_k * TN(x_i; mu_k, s_k)     (TN: Gaussian cut to [0, 1] and renormalized)
The numbers (w, mu, s) of q_i come from a small MLP with x_1 ... x_{i-1} as input. In the real network the MLP also gets the encoder's summary of the
spectrum; here every planet has its own ten MLPs, fitted to that planet's posterior samples. So this tests the SHAPES the head can make, not the learning.
Distinct samples are split 60 / 20 / 20 into fit / early stopping / score. Score = mean ln q on posterior samples, relative to one Gaussian in x with the
fit samples' mean and covariance (the KL-optimal Gaussian). The entropy of the ten-parameter posterior is not known, so only differences are given.
    JAX_PLATFORMS=cpu PYTHONPATH=. $JPY runs/2026_12_23_nine_gas_head_check/ar_head.py"""
import json
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax.scipy.special import log_ndtr
from scipy.stats import multivariate_normal
from sklearn.mixture import GaussianMixture

HERE = Path(__file__).parent
D = HERE.parent / "2026_12_22_nine_gas_retrievals/out"
LOW, HIGH = np.array([300.0, *[-9.0] * 9]), np.array([3000.0, *[-3.0] * 9])
DIM, K, WIDTH, N = 10, 5, 32, 4000
S_MIN, S_MAX = 1e-3, 3.0


def log_tn(x, mu, s):
    """ln density of a Gaussian (mu in [0, 1]) cut to [0, 1] and renormalized."""
    a, b = -mu / s, (1 - mu) / s
    z = jnp.exp(log_ndtr(b)) - jnp.exp(log_ndtr(a))          # >= 0.3 for mu in [0, 1], s <= 3 it is about 1 / (2.5 s): never tiny
    return -0.5 * ((x - mu) / s) ** 2 - jnp.log(s) - 0.5 * jnp.log(2 * jnp.pi) - jnp.log(z)


def split(raw):
    """raw [..., 3 K + 1] -> ln w [K + 1] (last: uniform part), mu, s [K]"""
    lw = jax.nn.log_softmax(raw[..., :K + 1])
    mu = jax.nn.sigmoid(raw[..., K + 1:2 * K + 1])
    s = jnp.exp(jnp.log(S_MIN) + (jnp.log(S_MAX) - jnp.log(S_MIN)) * jax.nn.sigmoid(raw[..., 2 * K + 1:]))
    return lw, mu, s


def log_q1(raw, x):
    """ln q_i(x_i), raw [..., 3 K + 1], x [...]"""
    lw, mu, s = split(raw)
    comp = lw[..., :K] + log_tn(x[..., None], mu, s)
    return jax.nn.logsumexp(jnp.concatenate([comp, lw[..., K:]], -1), -1)


def init(key):
    """Ten MLPs (input: DIM values, those from i on set to 0)."""
    k1, k2 = jax.random.split(key)
    b2 = jnp.zeros(3 * K + 1).at[K + 1:2 * K + 1].set(jnp.linspace(-1.5, 1.5, K))
    return dict(W1=jax.random.normal(k1, (DIM, WIDTH, DIM)) / np.sqrt(DIM), b1=jnp.zeros((DIM, WIDTH)),
                W2=0.1 * jax.random.normal(k2, (DIM, 3 * K + 1, WIDTH)) / np.sqrt(WIDTH), b2=jnp.tile(b2, (DIM, 1)))


MASK = np.tril(np.ones((DIM, DIM)), -1)                      # row i sees x_0 ... x_{i-1}


def raw_i(p, i, x, use):
    h = jnp.tanh(p["W1"][i] @ (MASK_J[i] * (2 * x - 1) * use) * 2 + p["b1"][i])
    return p["W2"][i] @ h + p["b2"][i]


MASK_J = jnp.asarray(MASK)


def log_q(p, x, use=1.0):
    """ln q(x) for one x [DIM]; all ten factors at once, because x is known. use = 0: no conditioning (independent marginals)."""
    return sum(log_q1(raw_i(p, i, x, use), x[i]) for i in range(DIM))


def sample(p, key, n, use=1.0):
    """n draws, one parameter after the other: pick a component, draw from it (inverse of the cut Gaussian's CDF)."""
    x = jnp.zeros((n, DIM))
    for i in range(DIM):
        key, a, b = jax.random.split(key, 3)
        lw, mu, s = split(jax.vmap(lambda v: raw_i(p, i, v, use))(x))  # noqa: B023
        k = jax.random.categorical(a, lw)
        u = jax.random.uniform(b, (n,))
        kk = jnp.minimum(k, K - 1)[:, None]
        m, sd = (jnp.take_along_axis(v, kk, 1)[:, 0] for v in (mu, s))
        c0, c1 = jax.scipy.stats.norm.cdf(-m / sd), jax.scipy.stats.norm.cdf((1 - m) / sd)
        g = m + sd * jax.scipy.stats.norm.ppf(jnp.clip(c0 + u * (c1 - c0), 1e-7, 1 - 1e-7))
        x = x.at[:, i].set(jnp.where(k == K, u, jnp.clip(g, 0.0, 1.0)))
    return x


def data(f, rng):
    """Fit, stop, score samples [N, DIM] of one planet: distinct samples split first, then drawn with their weights."""
    r = np.load(f)
    x, w = (r["samples"][:, :DIM] - LOW) / (HIGH - LOW), r["weights"]
    part = rng.choice(3, len(x), p=(0.6, 0.2, 0.2))
    return [x[i][rng.choice(len(i), N, p=w[i] / w[i].sum())] for i in (np.flatnonzero(part == j) for j in range(3))]


def fit(X, V, use, steps=2000, every=50):
    """One head per planet, all planets at once. X, V [P, N, DIM]. Returns the parameters with the best score on V."""
    P = len(X)
    p = jax.vmap(init)(jax.random.split(jax.random.PRNGKey(0), P))
    opt = optax.adamw(optax.cosine_decay_schedule(1e-2, steps), weight_decay=1e-3)
    st = opt.init(p)
    score = jax.jit(jax.vmap(lambda q, v: jax.vmap(partial(log_q, q, use=use))(v).mean()))

    @jax.jit
    def step(p, st, key):
        idx = jax.random.randint(key, (P, 256), 0, X.shape[1])
        xb = jnp.take_along_axis(X, idx[..., None], 1)
        g = jax.grad(lambda q: -jax.vmap(lambda a, b: jax.vmap(partial(log_q, a, use=use))(b).mean())(q, xb).sum())(p)
        up, st = opt.update(g, st, p)
        return optax.apply_updates(p, up), st

    best, bp = np.full(P, -np.inf), p
    for t in range(steps):
        p, st = step(p, st, jax.random.PRNGKey(t + 1))
        if (t + 1) % every == 0:
            v = np.asarray(score(p, V))
            better = v > best
            best = np.where(better, v, best)
            bp = jax.tree_util.tree_map(lambda a, b: jnp.where(better.reshape((-1,) + (1,) * (a.ndim - 1)), a, b), p, bp)  # noqa: B023
    return bp


if __name__ == "__main__":
    # checks of the density itself: each 1-d factor integrates to 1; samples follow the density
    g = jnp.linspace(0, 1, 20001)
    raws = jax.random.normal(jax.random.PRNGKey(5), (200, 3 * K + 1)) * 2
    integ = jax.vmap(lambda r: jnp.trapezoid(jnp.exp(log_q1(jnp.tile(r, (len(g), 1)), g)), g))(raws)
    print(f"integral of 200 random 1-d factors: {integ.min():.5f} to {integ.max():.5f}")
    result = {}
    for s in ("D_ariel", "D_nirspec_prism", "D_soss_g395h_lrs"):
        t0 = time.time()
        rng = np.random.default_rng(3)
        files = [D / s / f"planet{i}_live250_seed0.npz" for i in range(100)]
        X, V, T = (np.stack(a) for a in zip(*(data(f, rng) for f in files)))
        gauss, mix, outside = [], [], []
        for i in range(100):
            m, c = X[i].mean(0), np.cov(X[i].T) + 1e-9 * np.eye(DIM)
            gauss.append(multivariate_normal(m, c).logpdf(T[i]).mean())
            dr = rng.multivariate_normal(m, c, 20000)
            outside.append(((dr < 0) | (dr > 1)).any(1).mean())
            mix.append(GaussianMixture(3, reg_covar=1e-5, random_state=0).fit(X[i]).score(T[i]))
        Xj, Vj, Tj = (jnp.asarray(a, jnp.float32) for a in (X, V, T))
        sc = {}
        for name, use in (("marginals", 0.0), ("autoregressive", 1.0)):
            p = fit(Xj, Vj, use)
            sc[name] = np.asarray(jax.vmap(lambda q, v: jax.vmap(partial(log_q, q, use=use))(v).mean())(p, Tj))  # noqa: B023
        gauss, mix = np.array(gauss), np.array(mix)
        vis = np.array([bool(np.load(f)["visible"]) for f in files])
        gain = dict(mix3=mix - gauss, marginals=sc["marginals"] - gauss, autoregressive=sc["autoregressive"] - gauss)
        print(f"\n{s} ({time.time() - t0:.0f} s): gain over one Gaussian, nats per spectrum, ten outputs; Gaussian mass outside the prior: median {np.median(outside):.2f}")
        for k, v in gain.items():
            print(f"  {k:15s} mean {v.mean():5.2f}  median {np.median(v):5.2f}  10-90 % {np.quantile(v, .1):5.2f} {np.quantile(v, .9):5.2f}  visible {v[vis].mean():5.2f}  not visible {v[~vis].mean():5.2f}")
        result[s] = dict({k: v.tolist() for k, v in gain.items()}, outside=np.array(outside).tolist(), visible=vis.tolist())
        draws = np.asarray(jax.vmap(lambda q, k: sample(q, k, 4000))(p, jax.random.split(jax.random.PRNGKey(9), 100)))
        # check: samples of the head score like its own density says (E_q[ln q] by two routes would need the entropy; compare moments with the target instead)
        print("  max |mean(head) - mean(retrieval)| in posterior sd, median over planets:", np.round(np.median(np.abs(draws.mean(1) - T.mean(1)) / T.std(1), 0).max(), 3))
        np.savez_compressed(HERE / f"out/ar_{s}.npz", draws=draws.astype(np.float32), target=T.astype(np.float32), **{f"p_{k}": np.asarray(v) for k, v in p.items()})
    (HERE / "out/ar_result.json").write_text(json.dumps(result))
