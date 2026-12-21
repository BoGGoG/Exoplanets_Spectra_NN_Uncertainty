"""Simple physics checks of PLATON (slice 017, step 3). Skipped without PLATON's opacities.
PLATON changes global JAX settings on import, so they are restored afterwards."""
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
    a, rej = Gn.make_shard(run, table, cfg, 3, 100)
    b, _ = Gn.make_shard(run, table, cfg, 3, 100)
    assert len(a["theta"]) == 100 and a["theta"][:, 0].min() >= 10 and rej > 0
    np.testing.assert_array_equal(a["theta"], b["theta"])
    np.testing.assert_array_equal(a["depth"][:, 0], a["theta"][:, 0].astype(np.float32))
    np.testing.assert_array_equal(Gn.make_shard(run, table, cfg, 3, 60)[0]["theta"], a["theta"][:60])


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
