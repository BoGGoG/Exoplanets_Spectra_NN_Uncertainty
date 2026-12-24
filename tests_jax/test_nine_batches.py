"""Slice 019, P6: what reaches the loss, dummy rows, noise."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from jax.extend.core import Literal

from source_jax.binning import instruments
from source_jax.platon_sim import batches as B
from source_jax.platon_sim import testsets
from source_jax.platon_sim import train as T

from . import nine

NOISE = B.NoiseConfig()


def grads(models, micro):
    g, loss = T.step_gradient(T.make_grad_fn(50.0), models, micro)
    return [np.asarray(a) for a in jax.tree_util.tree_leaves(g)], np.asarray(loss), g, loss


def close(a, b, tol=3e-5):
    size = max(np.abs(y).max() for y in b[0])
    np.testing.assert_allclose(a[1], b[1], rtol=tol)
    for x, y in zip(a[0], b[0]):
        np.testing.assert_allclose(x, y, atol=tol * size, rtol=0)


def small_pool(db, n=400, longest=60, seed=(5,)):
    """Layouts of at most ``longest`` bins."""
    lay = B.Layouts.draw(db.edges, n, seed)
    i = np.flatnonzero(lay.n <= longest)
    pos, m, _ = B._segments(lay.start, i)
    return B.Layouts(lay.ia[pos], lay.ib[pos], np.concatenate([[0], np.cumsum(m)]))


@pytest.mark.parametrize("encoder", nine.ENCODERS)
@pytest.mark.parametrize("members", (1, 2))
def test_split_dummies_and_empty_classes(encoder, members):
    db = nine.database()
    lay = small_pool(db)
    models = T.init_ensemble(nine.model_config(encoder), members, jax.random.PRNGKey(1))
    pick = np.concatenate([np.flatnonzero(lay.n <= 16)[:5], np.flatnonzero((lay.n > 32) & (lay.n <= 48))[:3]])
    make = lambda tops: B.spectra(db, lay, NOISE, np.random.default_rng(3), np.arange(8), pick, tops, 1 / 8)  # noqa: E731
    big, micro = make([(64, 8)]), make([(16, 4), (32, 4), (64, 4)])
    assert len(big) == 1 and [m["mask"].shape for m in micro] == [(4, 16), (4, 16), (4, 64)]                   # the empty class (32) is skipped
    ref = grads(models, big)
    close(grads(models, micro), ref)                                                                          # (e), and unequal micro-batches = one big batch
    for m in micro:                                                                                           # dummies: copies of a real row, weight exactly 0
        for i in np.flatnonzero(~m["real"]):
            assert m["w"][i] == 0 and m["mask"][i].any() and all(np.array_equal(m[k][i], m[k][0]) for k in ("lo", "hi", "y", "sigma", "mask", "z"))
    part = next(m for m in micro if not m["real"].all())
    bare = {k: v[part["real"]] for k, v in part.items()}
    close(grads(models, [part]), grads(models, [bare]))                                                       # (a)

    opt = optax.adamw(1e-3)                                                                     # (b) the same decision with and without dummies
    apply_fn, state = T.make_apply_fn(opt, 100.0, 0.99), opt.init(eqx.filter(models, eqx.is_inexact_array))
    bad = lambda b: b | dict(y=np.where((np.arange(len(b["w"])) == 0)[:, None], np.nan, b["y"]))              # noqa: E731
    for f, want in ((lambda b: b, True), (bad, False)):
        for b in (part, bare):
            _, _, g, loss = grads(models, [f(b)])
            assert (np.asarray(apply_fn(models, state, eqx.filter(models, eqx.is_inexact_array), g, loss)[4]) == want).all()

    masked = part | dict(mask=part["mask"] & part["real"][:, None])                                           # (d) a fully masked dummy would break it
    assert not np.isfinite(grads(models, [masked])[1]).any()


def nan_operations(jaxpr, args, data):
    """Runs a jaxpr operation by operation: (outputs, does each depend on the data, operations with NaN in the result, number of operations checked).
    data: which of args are data. A NaN that is only a constant of the program does not count (``jnp.var`` in LayerNorm has one, for empty input)."""
    env, dep, found, count = dict(zip(jaxpr.invars, args)), dict(zip(jaxpr.invars, data)), [], 0
    read = lambda v: v.val if isinstance(v, Literal) else env[v]  # noqa: E731
    of_data = lambda v: not isinstance(v, Literal) and dep[v]  # noqa: E731
    for e in jaxpr.eqns:
        x, d = [read(v) for v in e.invars], [of_data(v) for v in e.invars]
        inner = e.params.get("jaxpr", e.params.get("call_jaxpr"))
        if inner is not None and e.primitive.name not in ("scan", "while"):
            if hasattr(inner, "consts"):
                assert not inner.consts
                inner = inner.jaxpr
            y, dy, f, k = nan_operations(inner, x, d)
            found, count = found + f, count + k
        else:
            y = e.primitive.bind(*x, **e.params)
            y = y if e.primitive.multiple_results else [y]
            dy, count = [any(d)] * len(y), count + 1
            if any(d) and any(jnp.issubdtype(jnp.asarray(a).dtype, jnp.floating) and np.isnan(a).any() for a in y):
                found.append(e.primitive.name)
        env |= dict(zip(e.outvars, y))
        dep |= dict(zip(e.outvars, dy))
    return [read(v) for v in jaxpr.outvars], [of_data(v) for v in jaxpr.outvars], found, count


@pytest.mark.parametrize("encoder", nine.ENCODERS)
def test_all_intermediate_values_finite(encoder):
    """(c) no operation of the forward and backward pass gives a NaN with dummy rows; the check does see a fully masked row."""
    db = nine.database()
    lay = small_pool(db, longest=8)
    models = T.init_ensemble(nine.model_config(encoder), 1, jax.random.PRNGKey(1))
    b = B.spectra(db, lay, NOISE, np.random.default_rng(3), np.arange(2), np.argsort(lay.n)[[0, -1]], [(12, 3)], 1 / 2)[0]
    assert not b["real"].all()
    arrays, static = eqx.partition(models, eqx.is_array)

    def f(a, b):
        return T.make_grad_fn(50.0).__wrapped__(eqx.combine(a, static), b)

    def run(b):
        b = {k: jnp.asarray(b[k]) for k in T.ARRAYS}
        closed = jax.make_jaxpr(f)(arrays, b)
        flat = [*closed.consts, *jax.tree_util.tree_leaves((arrays, b))]
        whole = closed.jaxpr.replace(invars=[*closed.jaxpr.constvars, *closed.jaxpr.invars], constvars=[])
        return nan_operations(whole, flat, [i >= len(closed.consts) for i in range(len(flat))])

    out, _, found, count = run(b)
    assert not found and count > 200 and all(np.isfinite(a).all() for a in out)
    assert run(b | dict(mask=b["mask"] & b["real"][:, None]))[2]


def kind(seed, i):
    """Which instrument a ``mixed_layout`` is (its first two random numbers), -1 = random grid."""
    r = np.random.default_rng([*seed, i])
    return r.integers(len(instruments.NAMES)) if r.random() < 0.25 else -1


def test_layout_frequencies():
    """Exact: the drawn pairs are used, once each. Statistical: shares per length class and kind like direct draws; two wrong rules are detected."""
    db, P, steps = nine.database(cells=300), 100_000, 200
    lay, ref = (B.Layouts.draw(db.edges, P, (s,), workers=6) for s in (11, 12))
    tops = B.class_tops(((64, 256), (128, 128), (256, 64), (512, 16), (2048, 4)), lay.n.max())
    st = B.Steps(db, lay, NOISE, tops, 512, seed=0)
    used, weight = [], np.zeros(len(tops))
    for s in range(steps):
        _, rows, idx = st.draw(s)
        seen = []
        for top, r, real in B.split(lay.n[idx], tops):
            assert (lay.n[idx[r]] <= top).all()
            seen.append(r[real])
            weight[[t for t, _ in tops].index(top)] += real.sum()
        assert np.array_equal(np.sort(np.concatenate(seen)), np.arange(512))
        used.append(idx)
    for m in (st.step(0), st.step(1)):                                        # the arrays themselves
        assert sum(b["w"].astype(float).sum() for b in m) == pytest.approx(1, abs=1e-6)
        assert {float(w) for b in m for w in b["w"][b["real"]]} == {1 / 512} and all((b["w"][~b["real"]] == 0).all() for b in m)
    _, rows, idx = st.draw(0)
    for b in st.step(0):
        np.testing.assert_array_equal(b["mask"].sum(1), lay.n[idx[b["rows"]]])
        np.testing.assert_array_equal(b["z"], db.z(rows[b["rows"]]).astype(np.float32))
    used, N = np.concatenate(used), 512 * steps
    edges = [0, *[t for t, _ in tops[:-1]], 10**9]
    share = lambda n: np.histogram(n, np.array(edges) + 0.5)[0] / len(n)  # noqa: E731

    def off(q, p, extra=1 / P + 1 / P):
        return np.abs(q - p) / np.sqrt(np.maximum(p * (1 - p), 1e-9) * (1 / N + extra))

    want = share(ref.n)
    assert off(share(lay.n[used]), want).max() < 4 and np.allclose(weight / N, share(lay.n[used]))
    kinds = [np.array([kind((s,), i) for i in range(P)]) for s in (11, 12)]
    count = lambda k: np.bincount(k + 1, minlength=len(instruments.NAMES) + 1) / len(k)  # noqa: E731
    assert off(count(kinds[0][used]), count(kinds[1])).max() < 4
    size = np.array([b for _, b in tops], float)
    for wrong in (size / size.sum(), want * size / (want * size).sum()):      # classes picked equally often, or by their share
        assert off(wrong, want).max() > 4


def test_noise_and_reproducibility():
    db = nine.database()
    lay = small_pool(db)
    a, b = (B.Steps(db, lay, NOISE, t, 64, seed=3) for t in ([(64, 64)], [(16, 8), (32, 8), (64, 8)]))
    x, y = a.step(5)[0], b.step(5)                                            # the split does not change the spectra
    for m in y:
        for i in np.flatnonzero(m["real"]):
            j = m["rows"][i]
            assert np.array_equal(m["y"][i][m["mask"][i]], x["y"][j][x["mask"][j]]) and np.array_equal(m["sigma"][i][m["mask"][i]], x["sigma"][j][x["mask"][j]])
    assert not np.array_equal(a.step(6)[0]["y"], x["y"]) and not np.array_equal(B.Steps(db, lay, NOISE, [(64, 64)], 64, 3, stream=1).step(5)[0]["y"], x["y"])
    idx = np.random.default_rng(0).integers(len(lay.n), size=20_000)
    pos, n, first = B._segments(lay.start, idx)
    lo, hi = db.edges[lay.ia[pos]], db.edges[lay.ib[pos]]
    s, per = B.draw_noise(np.random.default_rng(1), NOISE, lo, hi, n, first)
    ratio = np.log(s / testsets.sigma(lo, hi, np.repeat(per["level"], n)))
    shaped = np.repeat(per["shaped"], n)
    assert np.abs(ratio[~shaped]).max() < 1e-12 and ratio[shaped].std() > 0.2
    assert abs(per["shaped"].mean() - 0.5) < 0.015 and per["level"].min() >= 5 and per["level"].max() <= 500
    np.testing.assert_allclose(np.quantile(np.log(per["level"]), 0.5), np.log(50), atol=0.05)
    with pytest.raises(ValueError, match="longest class"):
        B.split(np.array([10, 90]), [(64, 4)])


def test_load_first_shard_by_shard(tmp_path):
    """Slice 020: the first n spectra across shards, equal to the whole set; no array larger than the result plus one shard."""
    import json
    import tracemalloc

    db = nine.database(90, 3, cells=40_000)               # large enough that the arrays outweigh the edges in meta.json
    for i in range(3):
        q = slice(30 * i, 30 * (i + 1))
        np.savez(tmp_path / f"shard_{i:05d}.npz", depth=db.packed[q], offset=db.offset[q], step=db.step[q], theta=db.theta[q], rp=np.zeros(30))
    lim = dict(planet_ranges=dict(T=[300.0, 3000.0]), log_x={n[4:]: [-9.0, -3.0] for n in db.names[1:]})
    (tmp_path / "meta.json").write_text(json.dumps(dict(config=lim, param_names=db.names, edges_um=db.edges.tolist(), platon_commit="test")))
    for n in (1, 30, 31, 75, 90):
        got = B.Database.load(tmp_path, n)
        for k in ("packed", "offset", "step", "theta"):
            a, b = getattr(got, k), getattr(db, k)[:n]
            assert a.dtype == b.dtype and np.array_equal(a, b), (n, k)
    tracemalloc.start()
    B.Database.load(tmp_path, 90)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 1.8 * db.packed.nbytes                       # measured 1.59 (result + one of three shards + overhead); the old loader needed 2.0
    with pytest.raises(ValueError, match="only 90"):
        B.Database.load(tmp_path, 91)
