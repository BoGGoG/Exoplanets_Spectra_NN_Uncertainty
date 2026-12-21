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
