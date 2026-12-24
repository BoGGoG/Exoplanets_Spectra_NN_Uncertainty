"""Slice 019, step 7: the final evaluation refuses to run without a freeze, after a change and a second time. No sealed file is opened."""

import importlib.util
import json

import numpy as np
import pytest

from .conftest import REPO

spec = importlib.util.spec_from_file_location("final_eval", REPO / "runs/2026_12_23_nine_gas_training/final_eval.py")
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)


def test_refusals(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "SETS", tmp_path / "none")
    monkeypatch.setattr(F, "RETRIEVALS", tmp_path / "none")
    monkeypatch.setattr(F, "evaluate", lambda *_: pytest.fail("must not get here"))
    ens = tmp_path / "ens"
    ens.mkdir()
    (ens / "ensemble.eqx").write_bytes(b"weights")
    (ens / "config.json").write_text("{}")

    def refused(text, unseal=True):
        with pytest.raises(SystemExit, match=text):
            F.run(ens, unseal)
    refused("--unseal", unseal=False)
    refused("freeze first")
    (ens / "freeze.json").write_text(json.dumps(F.fingerprint(ens)))
    refused("nothing was read")                                # frozen, but the files of the test sets are missing
    assert not (ens / "final").exists()
    (ens / "ensemble.eqx").write_bytes(b"other weights")
    refused("changed since the freeze.*ensemble.eqx")
    (ens / "ensemble.eqx").write_bytes(b"weights")
    (ens / "final").mkdir()
    (ens / "final/summary.json").write_text("{}")
    refused("already evaluated")
    with pytest.raises(SystemExit, match="already evaluated"):
        F.freeze(ens)


def test_share_counts_planets_as_units():
    hit = np.repeat(np.random.default_rng(0).random((4000, 1)) < 0.7, 10, 1)       # ten equal parameters: the error of 4,000, not of 40,000 cases
    p, se, n = F.share(hit, np.ones_like(hit))
    assert n == 40_000 and abs(p - 70) < 3 and abs(se - 100 * np.sqrt(0.21 / 4000)) < 0.03
    assert F.share(hit, np.zeros_like(hit)) is None
