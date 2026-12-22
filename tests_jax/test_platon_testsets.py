"""Fixed test sets A-C of the nine-gas database (slice 018, step 8). No PLATON needed."""
import numpy as np
import pytest

from source_jax.binning import instruments
from source_jax.platon_sim import loader as L, store, testsets as T


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    edges = np.geomspace(0.2, 29.01, 6001)
    depth = 0.01 + 1e-4 * np.cumsum(rng.normal(size=(8, 6000)), 1) / 50
    planets = dict(theta=rng.normal(size=(8, 10)), rp=rng.uniform(size=8), mp=rng.uniform(size=8), rs=rng.uniform(size=8))
    return edges, depth, store.pack(depth), planets


def test_sigma_rule():
    assert np.isclose(T.sigma(1.0, 1.01, 30.0), 30e-6 * np.sqrt(1.005 / 0.01 / 100))
    lo = np.array([1.0, 1.0]); hi = 1.0 + np.array([0.01, 0.02])
    s = T.sigma(lo, hi, 10.0)
    assert np.isclose(s[0] / s[1], np.sqrt(2), rtol=1e-2)                 # twice the width: sqrt 2 smaller
    assert np.allclose(T.sigma(lo, hi, 100.0), 10 * s)


def test_instrument_sets_cover_all_and_cap():
    sets = T.instrument_sets()
    used = {n for v in sets.values() for n in v}
    assert used == set(instruments.NAMES) and sets["niriss_soss"] == ("niriss_soss_o2", "niriss_soss_o1")
    assert len([k for k in sets if k not in T.COMBINED]) == 11
    for key, names in sets.items():
        lo, hi = T.instrument_bins(names)
        assert (np.diff(lo) >= 0).all() and (hi > lo).all()
        if "ariel" not in names:
            assert ((lo + hi) / 2 / (hi - lo)).max() <= T.R_CAP * 1.03, key   # instruments.layout rounds up to whole bins: up to 2.3 % above (MRS)
    assert np.array_equal(T.instrument_bins(("ariel",))[0], instruments.layout("ariel")[0])
    lo, _ = T.instrument_bins(T.COMBINED["soss_g395h_lrs"])
    assert len(lo) == sum(len(instruments.layout(n, T.R_CAP)[0]) for n in T.COMBINED["soss_g395h_lrs"])


def test_random_layouts_reproducible_per_planet():
    a, b = T.random_layouts(5), T.random_layouts(3)
    for (l1, h1), (l2, h2) in zip(a, b):
        assert np.array_equal(l1, l2) and np.array_equal(h1, h2)
    assert not np.array_equal(a[0][0], T.random_layouts(1, seed=1)[0][0])


def test_snapped_binning_equals_the_training_loader(data):
    edges, _, packed, _ = data
    lay = T.random_layouts(8)
    snap = T.snapped(edges, lay)
    y = T.bin_each(edges, packed, snap)
    for i, (lo, hi) in enumerate(lay):
        assert np.isin(snap[i][0], edges).all() and np.isin(snap[i][1], edges).all() and len(snap[i][0]) == len(lo)
        ia, ib = L.snap(edges, lo, hi)
        ref = L.bin_cpu(packed[0], packed[1], packed[2], np.array([i]), edges, ia[None], ib[None], np.array([len(lo)], np.int32))[0]
        assert np.allclose(y[i], ref, rtol=1e-6, atol=0)


def test_exact_binning_and_fixed_layout(data):
    edges, depth, packed, _ = data
    lay = T.random_layouts(8)
    y = T.bin_each(edges, depth, lay)
    for i, (lo, hi) in enumerate(lay):
        assert np.allclose(y[i], store.rebin(edges, depth[i:i + 1], lo, hi)[0])
    lo, hi = T.instrument_bins(("ariel",))
    assert np.allclose(T.bin_fixed(edges, depth, lo, hi, chunk=3), store.rebin(edges, depth, lo, hi))
    unpacked = store.unpack(*packed)
    assert np.allclose(T.bin_fixed(edges, packed, lo, hi, chunk=3), store.rebin(edges, unpacked, lo, hi))


def test_write_read_round_trip_and_noise(tmp_path, data):
    edges, depth, _, planets = data
    index = np.array([0, 3, 5])
    lay = T.random_layouts(8)
    lo, hi = [lay[i][0] for i in index], [lay[i][1] for i in index]
    yc = T.bin_each(edges, depth, list(zip(lo, hi)), rows=index)
    z = T.noise_z("x", [len(a) for a in lo])
    assert np.array_equal(z, T.noise_z("x", [len(a) for a in lo])) and not np.array_equal(z, T.noise_z("y", [len(a) for a in lo]))
    T.write(tmp_path, "x", planets, index, lo, hi, yc, z, dict(kind="test"))
    flat, meta = T.read(tmp_path / "x", level=30, pad=False)
    assert meta["n_spectra"] == 3 and meta["levels_ppm"] == list(T.LEVELS_PPM) and meta["kind"] == "test"
    assert np.allclose(flat["y"] - flat["y_clean"], T.sigma(flat["lo"], flat["hi"], 30) * z)
    assert np.allclose(flat["y_100"] - flat["y_clean"], 10 * (flat["y_10"] - flat["y_clean"]))   # levels share z
    assert np.array_equal(flat["theta"], planets["theta"][index])
    d, _ = T.read(tmp_path / "x", level=10)
    for k, i in enumerate(index):
        m = d["mask"][k]
        assert m.sum() == len(lo[k]) and np.array_equal(d["lo"][k][m], lo[k]) and np.allclose(d["y_clean"][k][m], yc[k])
    with pytest.raises(ValueError):
        T.write(tmp_path, "bad", planets, index, lo, hi, yc, z[:-1], {})
