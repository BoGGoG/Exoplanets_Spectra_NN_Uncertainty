"""Reference outputs of older networks (slice 019, step 1a, test P4): written with the model code of commit 417dc5e, before slice 019 changed it.
    JAX_PLATFORMS=cpu PYTHONPATH=. $JPY -m tests_jax.old_checkpoints        (writes ref/old_checkpoints.json; refuses to overwrite)
Cases: three checkpoints of slice 012 (Deep Sets, Set Transformer, flat) and freshly initialized small networks (no checkpoint needed).
Each: mu, L of a few made-up spectra (exact float32 values) and a hash of the gradient of the summed NLL. Bitwise only on the CPU."""

import hashlib
import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from source_jax.atmo import train as AT
from source_jax.binning import instruments
from source_jax.binning.layouts import pad, random_layout
from source_jax.binning.model import SetConfig, gaussian_nll
from source_jax.binning.train0a import ensemble_apply, init_ensemble

REPO = Path(__file__).resolve().parents[1]
REF = Path(__file__).parent / "ref/old_checkpoints.json"
RUN = "runs/2026_12_12_model_improvements"
CHECKPOINTS = {"deepsets": "out_base_s0", "settransformer": "out_dec200_st_s0", "flat": "out_flatnorm_s0"}
SMALL = dict(n_freq=4, phi_width=16, phi_depth=1, code_dim=8, rho_width=16, rho_depth=1, precision_feats=True, d_model=16, n_heads=2, n_layers=1, n_seeds=2)
NORM = dict(c_weighted=True, amp_norm=True, snr_sigma=True)
INIT = {"init_toy": None, "init_deepsets": {}, "init_multi": dict(NORM, resnet=True, pooling="multi"), "init_settransformer": dict(NORM, encoder="settransformer"),
        "init_gru": dict(NORM, encoder="gru"), "init_flat": dict(encoder="flat")}


def checkpoint_dir(name):
    """The run directory in this checkout or in the main one (outputs are not in git), or None."""
    for root in (REPO, REPO.parent / "Exoplanets_Marco"):
        if (root / RUN / CHECKPOINTS[name] / "ensemble.eqx").exists():
            return root / RUN / CHECKPOINTS[name]


def spectra(flat):
    """Padded batch of made-up spectra in Ariel's range: the Ariel bins (flat) or random layouts of different lengths."""
    rng = np.random.default_rng(19)
    lays = [instruments.layout("ariel")] * 4 if flat else [random_layout(rng, r_range=(1.0, 40.0), lam_range=(0.5, 7.8)) for _ in range(8)]
    LO, HI, M = pad(lays)
    c = np.exp(rng.normal(-6.0, 1.0, (len(lays), 1)))
    S = 0.02 * c * np.exp(rng.normal(0, 0.3, LO.shape))
    Y = c * (1 + 0.06 * np.sin(4 * np.log(LO) + rng.uniform(0, 6, c.shape))) + S * rng.standard_normal(LO.shape)
    return [jnp.asarray(a, jnp.float32) for a in (LO, HI, Y, S)] + [jnp.asarray(M)]


def outputs(models, flat):
    batch = spectra(flat)
    z = jnp.asarray(np.random.default_rng(20).uniform(-1.7, 1.7, (len(batch[0]), models.cfg.d_out)), jnp.float32)

    @eqx.filter_jit
    def f(m):
        def loss(m):
            mu, L = ensemble_apply(m, *batch)
            return jax.vmap(jax.vmap(gaussian_nll), in_axes=(0, 0, None))(mu, L, z).sum(), (mu, L)
        return eqx.filter_value_and_grad(loss, has_aux=True)(m)

    (_, (mu, L)), g = f(models)
    h = hashlib.sha256()
    for a in jax.tree_util.tree_leaves(eqx.filter(g, eqx.is_inexact_array)):
        h.update(np.asarray(a).tobytes())
    return dict(mu=np.asarray(mu).tolist(), L=np.asarray(L).tolist(), grad_sha256=h.hexdigest())


def compute(case):
    """The outputs of a case, or None if its checkpoint is not on this machine."""
    if case in INIT:
        cfg = SetConfig(**SMALL)
        cfg = cfg if INIT[case] is None else AT.atmo_set_config(SetConfig(**SMALL, **INIT[case]))
        return outputs(init_ensemble(cfg, 2, jax.random.PRNGKey(3)), case == "init_flat")
    d = checkpoint_dir(case)
    return None if d is None else outputs(AT.load(d)[0], case == "flat")


CASES = (*CHECKPOINTS, *INIT)

if __name__ == "__main__":
    if REF.exists():
        raise SystemExit(f"{REF} exists")
    if jax.default_backend() != "cpu":
        raise SystemExit("write it on the CPU")
    REF.parent.mkdir(exist_ok=True)
    out = {c: compute(c) for c in CASES}
    assert all(v is not None and np.isfinite(v["mu"]).all() and np.isfinite(v["L"]).all() for v in out.values())
    REF.write_text(json.dumps(out))
    print({c: v["grad_sha256"][:8] for c, v in out.items()})
