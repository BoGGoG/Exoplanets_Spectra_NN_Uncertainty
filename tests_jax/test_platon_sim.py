"""Simple physics checks of PLATON (slice 017, step 3). Skipped without PLATON's opacities.
PLATON changes global JAX settings on import, so they are restored afterwards."""
import tomllib
from pathlib import Path

import jax
import numpy as np
import pytest

from source_jax.platon_sim import single as S

pytestmark = pytest.mark.skipif(not S.opacities_installed(), reason="PLATON opacities not installed")

T, LOG_X, PLANET = 1200.0, np.array([-4.0, -5.0, -6.0, -4.0, -6.0]), dict(rp_jup=1.2, mp_jup=0.6, rs_sun=1.0)
RP = 1.2 * S.R_JUP
KB, AMU, G = 1.380649e-23, 1.66053907e-27, 6.674e-11


def scale_height(T=T, log_x=LOG_X):
    names, x = S.mixing_ratios(log_x)
    m = dict(H2=2.0158, He=4.0026, H2O=18.0152, CO2=44.01, CH4=16.0423, CO=28.01, NH3=17.031)
    return KB * T / (sum(m[k] * v for k, v in zip(names, x)) * AMU * G * 0.6 * S.M_JUP / RP**2)


@pytest.fixture(scope="module")
def calc():
    old = {k: getattr(jax.config, k) for k in ("jax_enable_x64", "jax_default_matmul_precision")}
    edges = np.geomspace(0.5, 7.8, 101)
    yield S.make_calculator(edges[:-1], edges[1:])
    for k, v in old.items():
        jax.config.update(k, v)


def radius(calc, T=T, log_x=LOG_X, **kw):
    lam, d = S.transit_depth(calc, T, log_x, **PLANET, **kw)
    return lam, np.sqrt(d) * S.R_SUN


def test_mixing_ratios_sum_to_one():
    names, x = S.mixing_ratios(LOG_X)
    assert np.isclose(x.sum(), 1.0) and np.isclose(x[1] / x[0], S.HE_H2) and names[2:] == list(S.GASES)


def test_transparent_atmosphere_is_the_planet(calc):
    _, r = radius(calc, add_gas_absorption=False, add_scattering=False, add_collisional_absorption=False)
    np.testing.assert_allclose(r, RP, rtol=1e-5)


def test_rayleigh_slope(calc):
    """dR / d ln(lambda) = -4 H; H grows with height (gravity falls), so compare with H at the mean radius."""
    lam, r = radius(calc, add_gas_absorption=False, add_collisional_absorption=False, scattering_factor=1e3)
    blue = lam < 1.0
    slope = np.polyfit(np.log(lam[blue]), r[blue], 1)[0]
    np.testing.assert_allclose(slope, -4 * scale_height() * (r[blue].mean() / RP) ** 2, rtol=0.03)


def test_more_water_raises_the_water_bands(calc):
    lam, a = radius(calc)
    _, b = radius(calc, log_x=LOG_X + np.array([1.0, 0, 0, 0, 0]))
    band, window = np.argmin(abs(lam - 2.7)), np.argmin(abs(lam - 4.3))   # 4.3 um: CO2
    assert 1.0 < (b - a)[band] / scale_height() < 3.5                    # ln 10 = 2.3 H if saturated
    assert abs((b - a)[window]) < 0.3 * (b - a)[band]


def test_high_cloud_deck_is_flat(calc):
    _, clear = radius(calc)
    _, cloudy = radius(calc, cloudtop_pressure=0.1)
    assert np.ptp(cloudy) < 0.35 * np.ptp(clear) and cloudy.min() > clear.min()


def test_features_grow_with_temperature(calc):
    """Same opacities, only H changes: 10 % more T gives about 10 % larger features."""
    _, a = radius(calc)
    _, b = radius(calc, T=1.1 * T)
    assert 1.05 < np.ptp(b) / np.ptp(a) < 1.25


@pytest.mark.parametrize("mode", ["vmap", "map"])
@pytest.mark.parametrize("isothermal", [True, False])
def test_batched_equals_platon(calc, mode, isothermal):
    """100 random planets (ABC priors) against ``compute_depths``, including which ones are rejected."""
    from platon.errors import AtmosphereError
    from platon.TP_profile import Profile

    from source_jax.platon_sim import forward as F

    rng, b, m = np.random.default_rng(0), 100, 4 if mode == "vmap" else 20   # vmap: about 0.55 GB of GPU memory per spectrum
    t = rng.uniform(200, 3000, b)
    lx = rng.uniform([-9, -9, -9, -6, -9], [-3, -4, -3, -3, -4], (b, 5))
    rp, mp, rs = rng.uniform(0.2, 1.8, b), 10 ** rng.uniform(-1.5, 0.5, b), rng.uniform(0.5, 2, b)
    prof = np.repeat(t[:, None], S.N_LAYERS, 1) * (1 if isothermal else np.linspace(0.8, 1.2, S.N_LAYERS))
    model = F.make(calc=calc, isothermal=isothermal)
    d, unbound = (np.concatenate(v) for v in zip(*[map(np.asarray, F.depths(model, prof[i:i + m], lx[i:i + m], rp[i:i + m], mp[i:i + m],
                                                                           rs[i:i + m], mode=mode)) for i in range(0, b, m)]))
    p = np.geomspace(S.P_TOP, S.P_BOTTOM, S.N_LAYERS)
    n_ok = 0
    for i in range(b):
        names, x = S.mixing_ratios(lx[i])
        try:
            ref = calc.compute_depths(Profile(p, prof[i]), rs[i] * S.R_SUN, mp[i] * S.M_JUP, rp[i] * S.R_JUP, logZ=None, CO_ratio=None,
                                      gases=names, vmrs=x)[1]
        except AtmosphereError:
            assert unbound[i]
            continue
        assert not unbound[i]
        np.testing.assert_allclose(d[i], ref, rtol=1e-5)
        n_ok += 1
    assert n_ok > 50


def test_sun_temperature_default():
    from platon.constants import Teff_sun

    from source_jax.platon_sim import forward as F
    assert F.T_SUN == Teff_sun


def test_rebin_is_exact_for_stored_cells():
    from source_jax.platon_sim import store

    lam = np.geomspace(0.5, 7.8, 4001); e = store.coarse_edges(lam, 8)
    v = np.random.default_rng(0).normal(size=(3, 500))
    assert len(e) == 501 and store.coarsen(np.ones((2, 4001)), 8).shape == (2, 500)
    np.testing.assert_allclose(store.rebin(e, v, e[:-1], e[1:]), v, atol=1e-9)                       # the cells themselves
    both = store.rebin(e, v, e[:-1:2], e[2::2]); w = np.diff(e)
    np.testing.assert_allclose(both, (v[:, ::2] * w[::2] + v[:, 1::2] * w[1::2]) / (w[::2] + w[1::2]), atol=1e-9)
    with pytest.raises(ValueError):
        store.rebin(e, v, [0.3], [0.6])


def test_make_shard_replaces_rejected_planets():
    from source_jax.platon_sim import generate as Gn

    table = {k: np.arange(50.0) for k in ("T", "rp", "mp", "rs", "ts")} | {k: np.arange(50) for k in ("abc_row", "planet")}
    cfg = Gn.Config(batch=40)
    run = lambda T, x, *a: (np.repeat(T[:, None], 4, 1), T < 10)  # noqa: E731
    a, rej, deep = Gn.make_shard(run, table, cfg, 3, 100)
    b, _, _ = Gn.make_shard(run, table, cfg, 3, 100)
    assert len(a["theta"]) == 100 and a["theta"][:, 0].min() >= 10 and rej > 0 and deep == 0
    np.testing.assert_array_equal(a["theta"], b["theta"])
    np.testing.assert_array_equal(a["depth"][:, 0], a["theta"][:, 0].astype(np.float32))
    np.testing.assert_array_equal(Gn.make_shard(run, table, cfg, 3, 60)[0]["theta"], a["theta"][:60])


def test_make_shard_replaces_too_deep_spectra():
    """max_depth (slice 018: 1.0): spectra deeper than it in any cell are replaced and counted apart from the unbound planets."""
    from source_jax.platon_sim import generate as Gn

    table = {k: np.arange(50.0) for k in ("T", "rp", "mp", "rs", "ts")} | {k: np.arange(50) for k in ("abc_row", "planet")}
    run = lambda T, x, *a: (np.column_stack([np.full_like(T, 0.5), T / 40, np.full_like(T, 0.1), np.full_like(T, 0.1)]), T < 10)  # noqa: E731  deep for T > 40
    a, rej, deep = Gn.make_shard(run, table, Gn.Config(batch=40, max_depth=1.0), 3, 100)
    assert len(a["theta"]) == 100 and a["depth"].max() <= 1 and a["theta"][:, 0].min() >= 10 and rej > 0 and deep > 0
    a, rej, deep = Gn.make_shard(run, table, Gn.Config(batch=40), 3, 100)
    assert a["depth"].max() > 1 and deep == 0
    with pytest.raises(ValueError):
        Gn.Config(max_depth=0)


NINE = (*S.GASES, "HCN", "SO2", "C2H2", "CS2")


@pytest.fixture(scope="module")
def calc9():
    old = {k: getattr(jax.config, k) for k in ("jax_enable_x64", "jax_default_matmul_precision")}
    edges = np.geomspace(0.5, 7.8, 101)
    yield S.make_calculator(edges[:-1], edges[1:], gases=NINE)
    for k, v in old.items():
        jax.config.update(k, v)


@pytest.mark.parametrize("gas, band", [("HCN", 3.0), ("SO2", 7.35), ("C2H2", 3.05), ("CS2", 6.55)])
def test_new_gas_absorbs_in_its_band(calc9, gas, band):
    """Known strong bands: HCN 3.0, SO2 7.3 (nu3), C2H2 3.0, CS2 6.5 um."""
    low, high = np.full(9, -9.0), np.full(9, -9.0)
    high[NINE.index(gas)] = -4
    lam, a = S.transit_depth(calc9, T, low, **PLANET, gases=NINE)
    _, b = S.transit_depth(calc9, T, high, **PLANET, gases=NINE)
    near = abs(np.log(lam / band)) < 0.04
    assert (b - a)[near].max() > 0.5 * (b - a).max() and (b - a)[near].max() > 2 * abs(np.median(b - a))   # C2H2 absorbs almost everywhere


def test_batched_nine_gases_other_atmosphere(calc9):
    """Batched = ``compute_depths`` with nine gases and pressure grid, He / H2 other than the defaults."""
    from platon.TP_profile import Profile

    from source_jax.platon_sim import forward as F

    atm = S.Atmosphere(gases=NINE, he_h2=0.1, p_top=0.1, n_layers=60)
    model = F.make(calc=calc9, atm=atm)
    rng, b = np.random.default_rng(0), 20
    t, lx = rng.uniform(300, 2500, b), rng.uniform(-9, -3, (b, 9))
    d, unbound = map(np.asarray, F.depths(model, t, lx, np.full(b, 1.2), np.full(b, 1.0), np.full(b, 1.0)))
    assert not unbound.any()
    for i in range(b):
        names, x = S.mixing_ratios(lx[i], 0.1, NINE)
        ref = calc9.compute_depths(Profile(np.geomspace(0.1, 1e6, 60), np.full(60, t[i])), S.R_SUN, S.M_JUP, 1.2 * S.R_JUP, logZ=None,
                                   CO_ratio=None, gases=names, vmrs=x)[1]
        np.testing.assert_allclose(d[i], ref, rtol=1e-5)
    with pytest.raises(ValueError):
        F.depths(model, t, lx[:, :5], t, t, t)


def test_config_is_saved_completely(tmp_path):
    """Everything is in meta.json; a set from before these fields existed can be continued, one with other physics cannot."""
    import json

    from source_jax.platon_sim import generate as Gn

    planets = tmp_path / "planets.npz"
    np.savez(planets, planet_temp_model=[900.0, 1200.0], planet_radius=[1.0, 1.2], planet_mass=[1.0, 0.8], star_radius=[1.0, 1.1],
             star_temperature=[5700.0, 6000.0])
    kw = dict(n=2, shard_size=2, batch=2, lam_min=2.0, lam_max=2.2, planets=str(planets))
    Gn.generate(Gn.Config(**kw), tmp_path / "a")
    f = tmp_path / "a/meta.json"
    meta = json.loads(f.read_text())
    assert Gn.Config(**meta["config"]) == Gn.Config(**kw) and meta["param_names"][1:] == [f"log_{g}" for g in S.GASES]
    assert meta["config"]["p_top"] == 1e-4 and meta["config"]["log_x"]["CO"] == [-6, -3] and meta["platon_settings"]["add_scattering"]
    for k in ("p_top", "p_bottom", "n_layers", "he_h2", "log_x"):
        del meta["config"][k]
    f.write_text(json.dumps(meta))
    Gn.generate(Gn.Config(**kw), tmp_path / "a")
    for other in (dict(p_top=0.1), dict(log_x=dict(reversed(Gn.LOG_X.items())))):
        with pytest.raises(ValueError):
            Gn.generate(Gn.Config(**kw, **other), tmp_path / "a")
    with pytest.raises(ValueError):
        Gn.Config(log_x=dict(H2O=(-3, -9)))


def test_config_defaults_are_the_constants():
    from source_jax.platon_sim import generate as Gn
    assert Gn.Config().atmosphere() == S.Atmosphere()


# ------------------------------------------------------------------------------------------------ slice 018: uniform planets, packed storage

RUN018 = Path(__file__).resolve().parents[1] / "runs/2026_12_21_nine_gas_database/config.toml"


def config018(**kw):
    from source_jax.platon_sim import generate as Gn
    return Gn.Config(**tomllib.loads(RUN018.read_text()) | kw)


def test_pack_rounds_by_at_most_half_a_step():
    from source_jax.platon_sim import store

    rng = np.random.default_rng(0)
    d = np.vstack([0.01 + 1e-4 * rng.random((3, 2000)), np.full((1, 2000), 0.02)]).astype(np.float32)
    q, lo, step = store.pack(d)
    back = store.unpack(q, lo, step)
    assert q.dtype == np.uint16 and back.dtype == np.float32
    assert (np.abs(back.astype(float) - d) <= 0.5 * np.ptp(d, axis=1, keepdims=True) / 65535 + 2e-9).all()   # 2e-9: float32 at 0.02


def test_uniform_prior():
    """Uniform, independent, inside the ranges of the config; every spectrum its own planet; a larger set contains the smaller one."""
    from source_jax.platon_sim import generate as Gn

    cfg = config018(shard_size=20000, batch=5000)
    run = lambda T, x, rp, mp, rs, ts: (np.repeat(rp[:, None] / 10, 4, 1), mp < 0.02)  # noqa: E731  depth < 1: not cut by max_depth
    a, rejected, _ = Gn.make_shard(run, None, cfg, 2, 20000)
    cols = np.column_stack([a["theta"], a["rp"], a["mp"], a["rs"]])
    ranges = np.array([cfg.planet_ranges["T"], *cfg.log_x.values(), *(cfg.planet_ranges[k] for k in ("rp", "mp", "rs"))])
    u = (cols - ranges[:, 0]) / np.ptp(ranges, axis=1)
    assert cols.shape == (20000, 13) and u.min() >= 0 and u.max() <= 1 and rejected > 0 and a["mp"].min() >= 0.02
    assert np.abs(np.quantile(u, [0.1, 0.5, 0.9], axis=0) - np.array([[0.1], [0.5], [0.9]])).max() < 0.02
    assert np.abs(np.corrcoef(u.T) - np.eye(13)).max() < 0.04
    assert (a["ts"] == cfg.t_star).all() and "abc_row" not in a
    np.testing.assert_array_equal(a["planet"], 40000 + np.arange(20000))
    np.testing.assert_array_equal(Gn.make_shard(run, None, cfg, 2, 7000)[0]["theta"], a["theta"][:7000])
    assert not np.isin(Gn.make_shard(run, None, config018(seed=1, shard_size=20000), 2, 1000)[0]["theta"][:, 0], a["theta"][:, 0]).any()


def test_config018_is_the_table():
    """The settings asked for: Gaurav's table (all gases the same range), supervisor's wavelengths, R = 5,000; top 1e-9 bar with 143 layers (Marco, 2026-12-22)."""
    cfg = config018()
    assert cfg.planet_ranges == dict(rs=[0.5, 2], rp=[0.1, 2], mp=[0.01, 5], T=[300, 3000])
    assert tuple(cfg.log_x) == NINE and all(r == [-9, -3] for r in cfg.log_x.values())
    assert (cfg.p_top, cfg.p_bottom, cfg.n_layers, cfg.he_h2, S.R_GRID // cfg.coarsen, cfg.max_depth) == (1e-4, 1e6, 143, 0.17, 5000, 1.0)
    for bad in (dict(planet_ranges=dict(T=[300, 3000])), dict(planet_ranges=cfg.planet_ranges | dict(T=[300, 5000])), dict(storage="int8")):
        with pytest.raises(ValueError):
            config018(**bad)


def test_generate018_end_to_end(tmp_path):
    """Three planets on the whole range: covers 0.2-29 um, equals PLATON's own function with the same settings, and is not continued with others."""
    from platon.constants import M_jup, R_jup, R_sun
    from platon.TP_profile import Profile
    from platon.transit_depth_calculator import TransitDepthCalculator

    from source_jax.platon_sim import generate as Gn, store

    old = {k: getattr(jax.config, k) for k in ("jax_enable_x64", "jax_default_matmul_precision")}
    try:
        cfg = config018(n=3, shard_size=3, batch=4)
        Gn.generate(cfg, tmp_path)
        d, meta = Gn.load(tmp_path)
        raw, _ = Gn.load(tmp_path, unpack=False)
        e = np.array(meta["edges_um"])
        assert e[0] <= 0.2 and e[-1] >= 29 and np.isclose(1 / np.median(np.diff(np.log(e))), 5000, rtol=1e-3)
        assert raw["depth"].dtype == np.uint16 and d["depth"].shape == (3, len(e) - 1) and np.isfinite(d["depth"]).all()
        assert meta["param_names"] == ["T", *(f"log_{g}" for g in NINE)]
        with pytest.raises(ValueError):
            Gn.generate(config018(n=3, shard_size=3, batch=4, p_top=0.1), tmp_path)

        calc = TransitDepthCalculator(include_opacities=list(NINE), ref_pressure=1e6)
        for i in range(3):   # as in Gaurav's notebook: own constants, gases before H2 and He, no H-
            x = 10 ** d["theta"][i, 1:]
            h2 = (1 - x.sum()) / 1.17
            lam, ref, _ = calc.compute_depths(Profile(np.geomspace(cfg.p_top, cfg.p_bottom, cfg.n_layers), np.full(cfg.n_layers, d["theta"][i, 0])), d["rs"][i] * R_sun, d["mp"][i] * M_jup,
                                              d["rp"][i] * R_jup, logZ=None, CO_ratio=None, gases=[*NINE, "H2", "He"], vmrs=np.array([*x, h2, 0.17 * h2]),
                                              add_gas_absorption=True, add_collisional_absorption=True, add_H_minus_absorption=False, add_scattering=True)
            first = np.argmin(abs(np.asarray(lam) * 1e6 - np.sqrt(e[0] * e[1]) * np.exp(-1.5 / 20000)))
            ref = store.coarsen(np.asarray(ref)[first:first + 4 * (len(e) - 1)], 4)
            np.testing.assert_allclose(d["depth"][i], ref, rtol=2e-4)
    finally:
        for k, v in old.items():
            jax.config.update(k, v)
