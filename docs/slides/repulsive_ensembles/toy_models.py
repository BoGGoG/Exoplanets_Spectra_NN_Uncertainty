"""
Toy regression for the intro part of the deck: small networks on 1D data with a gap and x-dependent noise.
Trains (CPU, a few minutes) and writes assets/toy.npz; make_intro_figures.py plots it. Run from the repo root:
    JAX_PLATFORMS=cpu PYTHONPATH=. nice ~/miniconda3/envs/exoplanets-jax/bin/python docs/slides/repulsive_ensembles/toy_models.py
Same repulsion as the real runs (source_jax.repulsion): full-batch, median bandwidth, weight beta / N.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from source_jax.repulsion import repulsion_term

M, STEPS = 10, 6000
truth = lambda x: np.sin(1.6 * x) + 0.25 * x  # noqa: E731
noise = lambda x: 0.05 + 0.30 / (1 + np.exp(-2.5 * (x - 1.9)))  # noqa: E731  (small on the left, large on the right)


def make_data(n, seed):
    r = np.random.default_rng(seed)
    left = r.random(n) < 0.5
    x = np.where(left, r.uniform(-3.5, -1.2, n), r.uniform(0.8, 3.5, n))  # nothing in between
    return x, truth(x) + noise(x) * r.standard_normal(n)


def init(key):
    sizes, p = (1, 64, 64, 2), []
    for k, a, b in zip(jax.random.split(key, 3), sizes[:-1], sizes[1:]):
        k1, k2 = jax.random.split(k)
        p.append((jax.random.normal(k1, (a, b)) * (3.0 if a == 1 else 1.0) / np.sqrt(a), jax.random.uniform(k2, (b,), minval=-3, maxval=3) if a == 1 else jnp.zeros(b)))
    return p


def net(p, x):
    h = x[:, None]
    for w, b in p[:-1]:
        h = jnp.tanh(h @ w + b)
    w, b = p[-1]
    o = h @ w + b
    return o[:, 0], jax.nn.softplus(o[:, 1]) + 1e-5  # mu, sigma^2


def train(x, y, seed, kind="nll", beta=0.0, xrep=None, space="mu", m=M, steps=STEPS):
    """kind: 'mse' or 'nll'. beta: repulsion. xrep: where the functions are compared (default: the training points)."""
    x, y = jnp.asarray(x, jnp.float32), jnp.asarray(y, jnp.float32)
    ps = jax.vmap(init)(jax.random.split(jax.random.PRNGKey(seed), m))
    opt = optax.adamw(optax.cosine_decay_schedule(3e-3, steps), weight_decay=1e-3)

    def loss(ps):
        mu, s2 = jax.vmap(net, (0, None))(ps, x)
        fit = (0.5 * (y - mu) ** 2).mean(1) if kind == "mse" else (0.5 * (y - mu) ** 2 / s2 + 0.5 * jnp.log(s2)).mean(1)
        total = fit.sum()
        if beta > 0:
            f = mu if xrep is None else jax.vmap(net, (0, None))(ps, jnp.asarray(xrep, jnp.float32))[0]
            total = total + beta / x.size * repulsion_term(f)[0]
        return total

    @jax.jit
    def run(ps):
        st = opt.init(ps)

        def step(c, _):
            g = jax.grad(loss)(c[0])
            u, s = opt.update(g, c[1], c[0])
            return (optax.apply_updates(c[0], u), s), None

        return jax.lax.scan(step, (ps, st), None, length=steps)[0][0]

    return run(ps)


if __name__ == "__main__":
    out = {}
    grid = np.linspace(-5, 5, 401)
    pred = lambda ps: np.stack(jax.vmap(net, (0, None))(ps, jnp.asarray(grid, jnp.float32)))  # noqa: E731
    x, y = make_data(160, 1)
    out.update(grid=grid, x=x, y=y)
    out["mse"] = pred(train(x, y, 0, "mse"))
    out["nll"] = pred(train(x, y, 0))
    out["rep"] = pred(train(x, y, 0, beta=1.0))
    out["rep30"] = pred(train(x, y, 0, beta=30.0))
    out["repgap"] = pred(train(x, y, 0, beta=1.0, xrep=np.linspace(-3.5, 3.5, 60)))
    # more data: sigma_stat and sigma_syst in the data region
    xe = np.concatenate([np.linspace(-3.5, -1.2, 100), np.linspace(0.8, 3.5, 117)])
    ns, rows = [25, 50, 100, 200, 400, 800, 1600, 3200, 6400], []
    for n in ns:
        for s in range(3):  # 3 data sets per N; the members of one ensemble see bootstrap-free, identical data
            xd, yd = make_data(n, 100 + s)
            mu, s2 = jax.vmap(net, (0, None))(train(xd, yd, 10 + s), jnp.asarray(xe, jnp.float32))
            rows.append([n, np.sqrt(np.var(np.asarray(mu), 0, ddof=1).mean()), np.sqrt(np.asarray(s2).mean()), np.sqrt(((np.asarray(mu).mean(0) - truth(xe)) ** 2).mean())])
        print(rows[-3:], flush=True)
    out["scan"] = np.array(rows)
    np.savez_compressed(Path(__file__).parent / "assets/toy.npz", **out)
