"""Slice 011, step 3: Deep Sets on the ballpark generator (relative-depth model option, training pipeline, evaluation helpers)."""

import json

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from source_jax.atmo import generator as G
from source_jax.atmo.evaluate import merge_set, metrics
from source_jax.atmo.train import AtmoPool, AtmoTrainConfig, atmo_set_config, load, predict_z, prior_moments_f32, simulate_layouts, train
from source_jax.binning.layouts import pad, random_layout
from source_jax.binning.model import LOGC_SCALE, DeepSetsGaussian, SetConfig

SMALL = dict(n_freq=4, phi_width=16, phi_depth=1, code_dim=8, rho_width=16, rho_depth=1, precision_feats=True)


def _spectrum(seed=0, n_pad=None):
    rng = np.random.default_rng(seed)
    lay = random_layout(rng, r_range=(5.0, 50.0), lam_range=(G.LAM_MIN, G.LAM_MAX))
    d = simulate_layouts(G.make(), [lay], jax.random.PRNGKey(seed))
    if n_pad is not None:
        LO, HI, M = pad([lay], n_pad=n_pad)
        n = lay[0].size
        y = np.zeros((1, n_pad)); s = np.ones((1, n_pad))
        y[:, :n], s[:, :n] = d["y"][:, :n], d["sigma"][:, :n]
        d = dict(LO=LO, HI=HI, M=M, y=y, sigma=s)
    return [jnp.asarray(d[k][0], jnp.float32) for k in ("LO", "HI", "y", "sigma")] + [jnp.asarray(d["M"][0])]


def test_relative_mode_depends_on_depth_level_only_through_log_c():
    model = DeepSetsGaussian(atmo_set_config(SetConfig(**SMALL)), key=jax.random.PRNGKey(0))
    lo, hi, y, s, m = _spectrum()
    h1 = np.asarray(model.summary(lo, hi, y, s, m))
    h2 = np.asarray(model.summary(lo, hi, 3.0 * y, 3.0 * s, m))
    np.testing.assert_allclose(h1[:-1], h2[:-1], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(h2[-1] - h1[-1], np.log(3.0) / LOGC_SCALE, rtol=1e-4)
    assert h1.shape == (SMALL["code_dim"] + 1,)


def test_relative_mode_ignores_padded_bins():
    model = DeepSetsGaussian(atmo_set_config(SetConfig(**SMALL)), key=jax.random.PRNGKey(1))
    a = _spectrum(2, n_pad=128)
    b = _spectrum(2, n_pad=160)
    for x, z in zip(model(*a), model(*b)):
        np.testing.assert_allclose(np.asarray(x), np.asarray(z), rtol=1e-5, atol=1e-6)


def test_default_config_is_the_toy_model():
    cfg = SetConfig()
    assert cfg.y_mode == "toy" and cfg.rho_in == cfg.code_dim and (cfg.lam_min, cfg.lam_max) == (0.5, 9.5)


def test_pool_batches_and_specialist_layout():
    gen = G.make()
    m0, s0 = (jnp.asarray(a) for a in prior_moments_f32())
    pool = AtmoPool.build(np.random.default_rng(0), 200, r_range=(0.5, 100.0))
    rng = np.random.default_rng(1)
    LO, HI, Y, S, M, Z = pool.batch(gen, pool.choose(rng), jax.random.PRNGKey(0), 64, m0, s0)
    assert Z.shape == (64, 6) and LO.shape == M.shape and bool(jnp.all(jnp.isfinite(Y)))
    assert bool(jnp.all(jnp.where(M, Y > 0, True)))
    sp = AtmoPool.build(np.random.default_rng(0), 200, r_range=(0.5, 100.0), layout_set="ariel")
    assert len(sp.groups) == 1 and sp.groups[0]["lo"].shape == (1, 64) and int(sp.groups[0]["n"][0]) == 52


def test_merge_set_is_the_binned_merged_spectrum():
    """Merging the noise-free Ariel spectrum in pairs = binning the spectrum on the merged layout (top-hat averages add by width)."""
    gen, key = G.make(), jax.random.PRNGKey(5)
    d = simulate_layouts(gen, [G.ariel_layout()] * 4, key)
    m = merge_set(dict(d, y=d["mu"]))
    n2 = int(m["M"][0].sum())
    lay2 = (m["LO"][0, :n2], m["HI"][0, :n2])
    d2 = simulate_layouts(gen, [lay2] * 4, key)  # same key and batch size: same theta and nuisance
    np.testing.assert_allclose(d2["theta"], d["theta"])
    np.testing.assert_allclose(m["y"][:, :n2], d2["mu"][:, :n2], rtol=2e-5)


def test_merge_set_shapes_and_noise():
    d = simulate_layouts(G.make(), [G.ariel_layout()] * 4, jax.random.PRNGKey(0))
    m = merge_set(d)
    n2 = int(m["M"][0].sum())
    assert 26 <= n2 < 52
    # merged noise is smaller than the larger of the two merged bins' noise
    assert np.all(m["sigma"][:, :n2] <= d["sigma"][:, :52].max(1, keepdims=True))
    # mean depth is preserved (width-weighted)
    lo, hi = G.ariel_layout()
    w = hi - lo
    w2 = m["HI"][0, :n2] - m["LO"][0, :n2]
    np.testing.assert_allclose((d["y"][:, :52] * w).sum(1), (m["y"][:, :n2] * w2).sum(1), rtol=1e-6)


def test_metrics_on_a_calibrated_gaussian():
    rng = np.random.default_rng(0)
    b, d, M = 20000, 6, 5
    L = np.broadcast_to(0.5 * np.eye(d), (M, b, d, d)).copy()
    mu = np.zeros((M, b, d))
    z = 0.5 * rng.standard_normal((b, d))
    theta = z * 1.0
    s, _ = metrics(dict(mu=mu, L=L, z=z, theta=theta, n_bins=np.full(b, 10), m0=np.zeros(d), s0=np.ones(d)), flag=1.0)
    np.testing.assert_allclose(s["cov68"], 0.683, atol=0.01)
    np.testing.assert_allclose(s["cov95"], 0.95, atol=0.006)
    np.testing.assert_allclose(s["chi2_cov"]["68.3"], 0.683, atol=0.01)
    np.testing.assert_allclose(s["rmse_rel_prior"], 0.5, atol=0.01)
    assert s["D_median"] == 0.0


def test_tiny_training_run(tmp_path):
    tcfg = AtmoTrainConfig(n_members=2, steps=4, batch_size=8, grad_accum=2, pool_size=40, warmup=1, eval_every=2, n_val=16,
                           keep_best=True, ema_decay=0.9)
    train(SetConfig(**SMALL), tcfg, tmp_path, log=lambda *_: None)
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["set_config"]["d_out"] == 6 and meta["set_config"]["y_mode"] == "relative"
    models, scfg, _ = load(tmp_path)
    d = simulate_layouts(G.make(), [G.ariel_layout()] * 3, jax.random.PRNGKey(3))
    mu, L = predict_z(models, d["LO"], d["HI"], d["y"], d["sigma"], d["M"])
    assert mu.shape == (2, 3, 6) and L.shape == (2, 3, 6, 6) and np.all(np.isfinite(mu))
    hist = [json.loads(l) for l in (tmp_path / "history.jsonl").read_text().splitlines()]
    assert [h["step"] for h in hist] == [2, 4] and np.isfinite(hist[-1]["nll_ensemble"])


def test_clip_members_skips_nonfinite_member_and_keeps_others_bitwise():
    from source_jax.binning.train0a import clip_members, member_grad_norm
    g = {"a": jnp.asarray([[1.0, 2.0], [jnp.inf, 0.0], [300.0, 400.0]]), "b": jnp.asarray([[0.5], [1.0], [jnp.nan]])}
    gn = member_grad_norm(g)
    out = clip_members(g, gn, 100.0)
    np.testing.assert_array_equal(np.asarray(out["a"][0]), np.asarray(g["a"][0]))  # below the clip: unchanged
    assert np.all(np.asarray(out["a"][1]) == 0) and np.all(np.asarray(out["b"][2]) == 0) and np.all(np.asarray(out["a"][2]) == 0)
    scale = np.minimum(1.0, 100.0 / (np.asarray(gn) + 1e-12))
    np.testing.assert_array_equal(np.asarray(out["a"][0]), np.asarray(g["a"][0] * scale[0]))


def test_relative_precision_weight_is_bounded():
    from source_jax.binning.model import REL_W_CAP, tokens
    lo, hi = jnp.asarray([1.0, 2.0]), jnp.asarray([2.0, 3.0])
    y = jnp.asarray([1.0, 1.0]); s = jnp.asarray([1e-6, 1e-2])
    t = np.asarray(tokens(lo, hi, y, s, 2, precision_feats=True, relative=True))
    assert t[0, -2] < REL_W_CAP and t[0, -2] > 0.99 * REL_W_CAP and t[1, -2] < 0.4


def test_strata_by_prediction_are_calibrated_for_an_exact_posterior():
    """Conjugate Gaussian model: theta ~ N(0, 1), x = theta + N(0, 1); exact posterior N(x / 2, 1 / 2). Grouped by the true theta the
    extreme thirds show shrinkage (pull != 0); grouped by the predicted mean the coverage is nominal (the reason for strata_pred)."""
    rng = np.random.default_rng(1)
    b, d = 60000, 6
    theta = rng.standard_normal((b, d))
    x = theta + rng.standard_normal((b, d))
    mu = np.broadcast_to(x / 2, (2, b, d)).copy()
    L = np.broadcast_to(np.sqrt(0.5) * np.eye(d), (2, b, d, d)).copy()
    # theta in prior-standardized units; strata edges come from G.LOGX_RANGES, so place theta inside them via m0, s0
    m0 = np.concatenate([[1000.0], G.LOGX_RANGES.mean(1)]); s0 = np.concatenate([[300.0], (G.LOGX_RANGES[:, 1] - G.LOGX_RANGES[:, 0]) / 6])
    s, _ = metrics(dict(mu=mu, L=L, z=theta, theta=m0 + s0 * theta, n_bins=np.full(b, 10), m0=m0, s0=s0), flag=1.0)
    for name in G.PARAM_NAMES[1:]:
        low_true, low_pred = s["strata"][name][0], s["strata_pred"][name][0]
        assert low_true["pull_mean"] < -0.3                       # shrinkage when grouped by the truth
        assert abs(low_pred["pull_mean"]) < 0.05 and abs(low_pred["cov68"] - 0.683) < 0.02


def test_bounded_head():
    model = DeepSetsGaussian(atmo_set_config(SetConfig(**SMALL)), key=jax.random.PRNGKey(4))
    assert model.cfg.head == "bounded"
    big = jax.tree_util.tree_map(lambda a: a * 50.0 if eqx.is_inexact_array(a) else a, model)  # push the raw outputs far out
    for m in (model, big):
        mu, L = (np.asarray(a, np.float64) for a in m(*_spectrum(5)))
        d = np.diag(L)
        assert np.all(d > 0) and np.allclose(np.triu(L, 1), 0)
        assert np.all(np.abs(np.tril(L, -1) / d[:, None]) < m.cfg.offdiag_max + 1e-6)


def _resume_cfg():
    return AtmoTrainConfig(n_members=2, steps=6, batch_size=8, grad_accum=2, pool_size=40, warmup=1, eval_every=2, n_val=16,
                           keep_best=True, ema_decay=0.9, checkpoint_every=2)


def _leaves(models):
    return [np.asarray(x) for x in jax.tree_util.tree_leaves(eqx.filter(models, eqx.is_inexact_array))]


def test_resume_after_crash_and_after_stop_equals_uninterrupted(tmp_path):
    """Crash after step 5 (last checkpoint: step 4, truncated history line), resume; then stop on request after step 3 (checkpoint at 3),
    resume: same final weights, best step and validation history as one uninterrupted run."""
    quiet = dict(log=lambda *_: None)
    ref = train(SetConfig(**SMALL), _resume_cfg(), tmp_path / "ref", **quiet)
    ref_hist = [json.loads(l) for l in (tmp_path / "ref" / "history.jsonl").read_text().splitlines()]

    out = tmp_path / "crash"
    assert train(SetConfig(**SMALL), _resume_cfg(), out, stop_after=5, **quiet) is None
    assert json.loads((out / "ckpt" / "state.json").read_text())["step"] == 4
    assert [f.name for f in (out / "ckpt").glob("state*.eqx")] == ["state_4.eqx"]  # older checkpoints removed
    with open(out / "history.jsonl", "a") as f:
        f.write('{"step": 6, "trunc')
    res = train(SetConfig(**SMALL), _resume_cfg(), out, resume=True, **quiet)

    out2 = tmp_path / "stop"
    calls = iter(range(100))
    assert train(SetConfig(**SMALL), _resume_cfg(), out2, should_stop=lambda: next(calls) == 2, **quiet) is None  # true after step 3
    assert json.loads((out2 / "ckpt" / "state.json").read_text())["step"] == 3
    res2 = train(SetConfig(**SMALL), _resume_cfg(), out2, resume=True, **quiet)

    for o, r in ((out, res), (out2, res2)):
        for a, b in zip(_leaves(ref), _leaves(r)):
            np.testing.assert_array_equal(a, b)
        hist = [json.loads(l) for l in (o / "history.jsonl").read_text().splitlines()]
        assert [h["step"] for h in hist] == [2, 4, 6]
        np.testing.assert_allclose([h["nll_ensemble"] for h in hist], [h["nll_ensemble"] for h in ref_hist])
        assert json.loads((o / "meta.json").read_text())["selected"] == json.loads((tmp_path / "ref" / "meta.json").read_text())["selected"]


def test_resume_refuses_other_train_config(tmp_path):
    import pytest

    train(SetConfig(**SMALL), _resume_cfg(), tmp_path, stop_after=3, log=lambda *_: None)
    cfg = _resume_cfg()
    other = AtmoTrainConfig(**{**cfg.__dict__, "lr": 1e-3})
    with pytest.raises(ValueError, match="different train config"):
        train(SetConfig(**SMALL), other, tmp_path, resume=True, log=lambda *_: None)
    # the intervals may change
    train(SetConfig(**SMALL), AtmoTrainConfig(**{**cfg.__dict__, "eval_every": 3}), tmp_path, resume=True, log=lambda *_: None)


def test_nll_q_cap_is_exact_below_and_logarithmic_above():
    from source_jax.binning.model import gaussian_nll

    L = jnp.diag(jnp.array([0.5, 1.0, 2.0])) + jnp.tril(jnp.full((3, 3), 0.3), -1)
    mu = jnp.zeros(3)
    logdet = float(jnp.sum(jnp.log(jnp.diag(L))))
    for scale, expect_capped in ((0.5, False), (40.0, True)):
        z = scale * jnp.array([1.0, -1.0, 0.5])
        v = jax.scipy.linalg.solve_triangular(L, z - mu, lower=True)
        q = float(jnp.sum(v * v))
        assert (q > 50) == expect_capped
        want = 0.5 * (50 * (1 + np.log(q / 50)) if expect_capped else q) + logdet
        np.testing.assert_allclose(float(gaussian_nll(mu, L, z, q_cap=50.0)), want, rtol=1e-5)
        # off = the old formula, bit for bit
        assert float(gaussian_nll(mu, L, z)) == float(0.5 * jnp.sum(v * v) + jnp.sum(jnp.log(jnp.diag(L))))
        # gradient wrt mu: scaled by q_cap / q above the cap
        g_cap = jax.grad(lambda m: gaussian_nll(m, L, z, q_cap=50.0))(mu)
        g_raw = jax.grad(lambda m: gaussian_nll(m, L, z))(mu)
        np.testing.assert_allclose(np.asarray(g_cap), np.asarray(g_raw) * (50 / q if expect_capped else 1.0), rtol=1e-4)


def test_sick_members_and_merge():
    from source_jax.atmo.train import merge_members, sick_members

    np.testing.assert_array_equal(sick_members([-1.0, -1.1, 3.0, np.inf, -0.9], 1.0), [False, False, True, True, False])
    new = dict(w=jnp.arange(6.0).reshape(3, 2), count=jnp.asarray(7), f=None)
    old = dict(w=-jnp.ones((3, 2)), count=jnp.asarray(1), f=None)
    m = merge_members(new, old, np.array([False, True, False]))
    np.testing.assert_array_equal(np.asarray(m["w"]), [[0, 1], [-1, -1], [4, 5]])
    assert int(m["count"]) == 7  # scalars (Adam step count) are not per member


def test_rescue_runs_and_resume_with_rescue_equals_uninterrupted(tmp_path):
    """rescue_margin tiny: the worse of two members is 'sick' at every evaluation, so rescues happen until max_rescues; a crash and resume
    (the rescue snapshot is in the checkpoint) gives the same weights and history as one run."""
    cfg = AtmoTrainConfig(**{**_resume_cfg().__dict__, "rescue_margin": 1e-9, "max_rescues": 2, "nll_q_cap": 5.0})
    quiet = dict(log=lambda *_: None)
    ref = train(SetConfig(**SMALL), cfg, tmp_path / "ref", **quiet)
    hist = [json.loads(l) for l in (tmp_path / "ref" / "history.jsonl").read_text().splitlines()]
    resc = [h["rescue"] for h in hist if "rescue" in h]
    assert len(resc) == 2 and resc[-1]["counts"] in ([2, 0], [0, 2], [1, 1])  # one rescue per evaluation until a member has 2
    assert all(np.isfinite(h["nll_ensemble"]) for h in hist)

    out = tmp_path / "crash"
    assert train(SetConfig(**SMALL), cfg, out, stop_after=5, **quiet) is None
    res = train(SetConfig(**SMALL), cfg, out, resume=True, **quiet)
    for a, b in zip(_leaves(ref), _leaves(res)):
        np.testing.assert_array_equal(a, b)
    assert [json.loads(l) for l in (out / "history.jsonl").read_text().splitlines()] == [
        {**h, "time_s": json.loads(l)["time_s"]} for h, l in zip(hist, (out / "history.jsonl").read_text().splitlines())]


def test_stop_at_checkpoints_that_step(tmp_path):
    cfg = _resume_cfg()
    assert train(SetConfig(**SMALL), cfg, tmp_path, stop_at=3, log=lambda *_: None) is None
    assert json.loads((tmp_path / "ckpt" / "state.json").read_text())["step"] == 3


def test_decay_branch(tmp_path):
    """Parent stopped (checkpoint) at step 4; branch of 4 steps: lr continuous at 4 and linear to lr_final at 8, evaluations at 6 and 8,
    parent checkpoint untouched; a branch resumed after a crash equals an uninterrupted one."""
    from source_jax.atmo.train import branch_schedule, make_schedule

    quiet = dict(log=lambda *_: None)
    pcfg = AtmoTrainConfig(**{**_resume_cfg().__dict__, "steps": 20})
    parent = tmp_path / "parent"
    assert train(SetConfig(**SMALL), pcfg, parent, stop_at=4, **quiet) is None
    before = {f.name: f.read_bytes() for f in (parent / "ckpt").iterdir()}

    bcfg = AtmoTrainConfig(**{**pcfg.__dict__, "branch_from": str(parent), "branch_steps": 4})
    sched = branch_schedule(pcfg, 4, 4, pcfg.lr_final)
    np.testing.assert_allclose(float(sched(4)), float(make_schedule(pcfg)(4)), rtol=1e-6)
    np.testing.assert_allclose(float(sched(8)), pcfg.lr_final, rtol=1e-4)  # float32
    assert float(sched(4)) > float(sched(6)) > float(sched(8))

    ref = train(SetConfig(**SMALL), bcfg, tmp_path / "b_ref", **quiet)
    hist = [json.loads(l) for l in (tmp_path / "b_ref" / "history.jsonl").read_text().splitlines()]
    assert [h["step"] for h in hist] == [6, 8]
    assert json.loads((tmp_path / "b_ref" / "meta.json").read_text())["selected"]["step"] in (6, 8)
    assert {f.name: f.read_bytes() for f in (parent / "ckpt").iterdir()} == before

    out = tmp_path / "b_crash"
    assert train(SetConfig(**SMALL), bcfg, out, stop_after=7, **quiet) is None  # checkpoint at 6, dies after 7
    res = train(SetConfig(**SMALL), bcfg, out, resume=True, **quiet)
    for a, b in zip(_leaves(ref), _leaves(res)):
        np.testing.assert_array_equal(a, b)

    import pytest
    with pytest.raises(ValueError, match="parent"):
        train(SetConfig(**SMALL), AtmoTrainConfig(**{**bcfg.__dict__, "seed": 1}), tmp_path / "b_bad", **quiet)


def test_warm_restart_from_ensemble(tmp_path):
    """init_from: starts from the parent's weights (fresh Adam, own schedule, other data stream), same validation set; snapshots at
    snapshot_every; a resumed warm restart equals an uninterrupted one; init_from and branch_from exclude each other."""
    from source_jax.atmo.train import make_schedule

    quiet = dict(log=lambda *_: None)
    pcfg = AtmoTrainConfig(**{**_resume_cfg().__dict__, "steps": 4})
    parent = tmp_path / "parent"
    train(SetConfig(**SMALL), pcfg, parent, **quiet)
    rcfg = AtmoTrainConfig(**{**pcfg.__dict__, "steps": 8, "lr": 1e-3, "restarts": 1, "restart_decay": 0.5, "warmup": 1,
                              "init_from": str(parent / "ensemble_last.eqx"), "snapshot_every": 4, "checkpoint_every": 2})
    sched = make_schedule(rcfg)
    np.testing.assert_allclose(float(sched(1)), 1e-3, rtol=1e-6)
    np.testing.assert_allclose(float(sched(4)), 5e-4, rtol=1e-6)  # second cycle starts at lr * restart_decay

    # step 0 of the restart = the parent's final weights: same validation NLL as the parent's last evaluation
    from source_jax.atmo.train import evaluate_val, validation_set
    pm, _, _ = load(parent, "ensemble_last.eqx")
    m0, s0 = prior_moments_f32()
    v0 = evaluate_val(pm, validation_set(G.make(), rcfg), m0, s0)["nll_ensemble"]
    hp = [json.loads(l) for l in (parent / "history.jsonl").read_text().splitlines()]
    np.testing.assert_allclose(v0, hp[-1]["nll_ensemble"], rtol=1e-6)

    ref = train(SetConfig(**SMALL), rcfg, tmp_path / "r_ref", **quiet)
    assert all((tmp_path / "r_ref" / f"snap_{v}_{s}.eqx").exists() for v in ("raw", "ema") for s in (4, 8))
    out = tmp_path / "r_crash"
    assert train(SetConfig(**SMALL), rcfg, out, stop_after=5, **quiet) is None  # checkpoint at 4, dies after 5
    res = train(SetConfig(**SMALL), rcfg, out, resume=True, **quiet)
    for a, b in zip(_leaves(ref), _leaves(res)):
        np.testing.assert_array_equal(a, b)

    import pytest
    with pytest.raises(ValueError, match="exclude"):
        train(SetConfig(**SMALL), AtmoTrainConfig(**{**rcfg.__dict__, "branch_from": str(parent), "branch_steps": 2}), tmp_path / "x", **quiet)


def test_hold_decay_schedule(tmp_path):
    """lr_schedule = "hold_decay" (slice 014, step 2): warmup, constant lr, linear decay to lr_final over the last decay_steps; the default
    stays make_schedule; bad settings are refused; a short warm restart with it logs the scheduled lr."""
    import pytest

    from source_jax.atmo.train import atmo_schedule, make_schedule

    cfg = AtmoTrainConfig(steps=100, warmup=10, lr=1e-4, lr_final=1e-5, lr_schedule="hold_decay", decay_steps=20)
    sched = atmo_schedule(cfg)
    np.testing.assert_allclose([float(sched(s)) for s in (0, 5, 10, 50, 80, 90, 100)],
                               [0.0, 5e-5, 1e-4, 1e-4, 1e-4, 5.5e-5, 1e-5], rtol=1e-5, atol=1e-12)
    base = AtmoTrainConfig(steps=100, warmup=10)
    assert all(float(atmo_schedule(base)(s)) == float(make_schedule(base)(s)) for s in (0, 7, 10, 55, 100))
    for bad in (dict(decay_steps=0), dict(decay_steps=95), dict(restarts=1), dict(lr_schedule="linear")):
        with pytest.raises(ValueError):
            atmo_schedule(AtmoTrainConfig(**{**cfg.__dict__, **bad}))

    quiet = dict(log=lambda *_: None)
    pcfg = AtmoTrainConfig(**{**_resume_cfg().__dict__, "steps": 2})
    train(SetConfig(**SMALL), pcfg, tmp_path / "parent", **quiet)
    rcfg = AtmoTrainConfig(**{**pcfg.__dict__, "steps": 6, "warmup": 1, "lr": 1e-4, "lr_final": 1e-5, "lr_schedule": "hold_decay",
                              "decay_steps": 2, "eval_every": 1, "init_from": str(tmp_path / "parent" / "ensemble_last.eqx")})
    train(SetConfig(**SMALL), rcfg, tmp_path / "r", **quiet)
    hist = [json.loads(l) for l in (tmp_path / "r" / "history.jsonl").read_text().splitlines()]
    lrs = {h["step"]: h["lr"] for h in hist if "lr" in h}
    np.testing.assert_allclose([lrs[s] for s in (1, 4, 5, 6)], [1e-4, 1e-4, 5.5e-5, 1e-5], rtol=1e-5)
