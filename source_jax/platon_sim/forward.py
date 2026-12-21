"""Many PLATON spectra at once (slice 017, step 5). PLATON has no batched function; this maps its jitted core over a batch.
It uses private functions of PLATON (``_forward_model``, ``_forward_prep``), so the version is pinned: check the tests after an update.
Same physics and units as ``single.py``; planets PLATON would reject are flagged (``unbound``), not raised."""

from __future__ import annotations

from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import single as S
from . import store

PLATON_VERSION = "7.0"
T_SUN = 5772.0         # K, as platon.constants.Teff_sun (checked in the tests)
# Physics switches of PLATON, the same for every spectrum (saved with each data set). Clear: no cloud deck, no particles.
SETTINGS = dict(add_gas_absorption=True, add_H_minus_absorption=True, add_scattering=True, scattering_factor=1, scattering_slope=4,
                scattering_ref_wavelength=1e-6, add_collisional_absorption=True, cloudtop_pressure=np.inf, frac_scale_height=1,
                number_density=0, part_size=1e-6, part_size_std=0.5)


class Model(NamedTuple):
    cfg: Any              # PLATON's static (hashable) configuration
    data: Any             # PLATON's device arrays (opacities, grids, bins)
    template: jax.Array   # packed input vector; planet-dependent entries are overwritten
    lam: np.ndarray       # um, centre of the output bins / grid points
    n_gases: int = 5
    he_h2: float = S.HE_H2


def make(lo_um=None, hi_um=None, isothermal=True, calc=None, atm: S.Atmosphere | None = None) -> Model:
    """Output on the bins [lo, hi] (um), or on PLATON's whole grid. For an unbinned spectrum of a range see
    ``unbinned``. ``calc`` must have the opacities and the p_bottom of ``atm``."""
    import platon
    from platon._forward_prep import prepare_forward_inputs

    if platon.__version__ != PLATON_VERSION:
        raise RuntimeError(f"written for PLATON {PLATON_VERSION}, found {platon.__version__}")
    atm = S.Atmosphere() if atm is None else atm
    if atm.he_h2 <= 0:
        raise ValueError("he_h2 must be positive")
    calc = S.make_calculator(lo_um, hi_um, atm.p_bottom, atm.gases) if calc is None else calc
    names, vmr = S.mixing_ratios(np.full(len(atm.gases), -5.0), atm.he_h2, atm.gases)
    p = np.geomspace(atm.p_top, atm.p_bottom, atm.n_layers)
    t = np.full(atm.n_layers, 1000.0) if isothermal else np.linspace(900.0, 1100.0, atm.n_layers)
    cfg, inp, _ = prepare_forward_inputs(
        calc.atm, star_radius=S.R_SUN, planet_mass=S.M_JUP, planet_radius=S.R_JUP, P_profile=p, T_profile=t, logZ=None, CO_ratio=None,
        gases=names, vmrs=vmr, custom_abundances=None, T_star=None, T_het=None, het_cov_frac=None, ri=None, P_quench=1e-99,
        zero_opacities=[], stellar_blackbody=False, bot_pressure=np.inf, **SETTINGS)
    lam = calc.atm.lambda_grid if calc.atm.wavelength_bins is None else calc.atm._bin_info["bin_wavelengths"]
    return Model(cfg, calc.atm.device_data(), jnp.asarray(inp.packed), np.asarray(lam) * 1e6, len(atm.gases), atm.he_h2)


def range_calculator(lo_um, hi_um, include_opacities=S.GASES, downsample=1, ref_pressure=S.P_BOTTOM):
    """Calculator restricted to a wavelength range but **without** binning (one big bin selects the range, then the binning is removed)."""
    from platon.transit_depth_calculator import TransitDepthCalculator

    calc = TransitDepthCalculator(ref_pressure=ref_pressure, include_opacities=list(include_opacities), downsample=downsample)
    calc.change_wavelength_bins(1e-6 * np.array([[lo_um, hi_um]]))
    return calc


def unbinned(model: Model, calc) -> Model:
    return model._replace(data=model.data._replace(bin_idx=None, bin_w=None), lam=np.asarray(calc.atm.lambda_grid) * 1e6)


def _inputs(model, T, log_x, rp, mp, rs, ts):
    from platon import _forward_model as fm

    n, o = model.cfg.n_layers, fm.SC_N_SCALARS + fm.IX_N_INTS
    v = model.template.at[jnp.array([fm.SC_RS, fm.SC_MP, fm.SC_RP])].set(jnp.stack([rs * S.R_SUN, mp * S.M_JUP, rp * S.R_JUP]))
    v = v.at[fm.SC_T_STAR_HYDRO].set(ts)     # only for the "unbound" check
    v = v.at[o:o + n].set(jnp.broadcast_to(T, (n,)))
    x = 10.0 ** log_x
    h2 = (1.0 - x.sum()) / (1.0 + model.he_h2)
    return fm.ForwardInputs(packed=v, vmrs=jnp.concatenate([jnp.stack([h2, model.he_h2 * h2]), x]))


@partial(jax.jit, static_argnums=(0, 7, 8))
def _batch(cfg, data, template, he_h2, T, log_x, planet, mode, coarsen):
    from platon import _forward_model as fm

    model = Model(cfg, data, template, None, he_h2=he_h2)

    def one(a):
        out = fm._transit_depths_only(cfg, data, _inputs(model, a[0], a[1], *a[2]))
        return store.coarsen(out[:-2], coarsen), out[-2] > 0

    xs = (T, log_x, planet)
    return jax.vmap(one)(xs) if mode == "vmap" else jax.lax.map(one, xs)


def depths(model: Model, T, log_x, rp_jup, mp_jup, rs_sun, t_star=T_SUN, mode="map", coarsen=1):
    """(depth [b, n], unbound [b]). T [b] (isothermal) or [b, layers]; log_x [b, gases]. mode: "map" one after the other on the device, "vmap" together.
    t_star (K) only sets which planets count as unbound (PLATON uses the Sun's without it). coarsen = k: averages of k points (``store.py``)."""
    if np.shape(log_x)[1] != model.n_gases:
        raise ValueError(f"log_x has {np.shape(log_x)[1]} columns, the model {model.n_gases} gases")
    f = lambda a: jnp.asarray(a, jnp.float32)  # noqa: E731
    planet = (f(rp_jup), f(mp_jup), f(rs_sun), jnp.broadcast_to(f(t_star), (len(T),)))
    return _batch(model.cfg, model.data, model.template, model.he_h2, f(T), f(log_x), planet, mode, coarsen)
