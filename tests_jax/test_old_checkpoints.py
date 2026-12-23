"""P4 (slice 019): networks made before slice 019 give the same outputs and gradients bit for bit (reference: ``old_checkpoints.py``)."""

import json

import jax
import numpy as np
import pytest

from . import old_checkpoints as OC


@pytest.mark.skipif(jax.default_backend() != "cpu", reason="bitwise only on the CPU")
@pytest.mark.parametrize("case", OC.CASES)
def test_unchanged(case):
    got, ref = OC.compute(case), json.loads(OC.REF.read_text())[case]
    if got is None:
        pytest.skip("checkpoint not on this machine")
    np.testing.assert_array_equal(np.float32(got["mu"]), np.float32(ref["mu"]))
    np.testing.assert_array_equal(np.float32(got["L"]), np.float32(ref["L"]))
    assert got["grad_sha256"] == ref["grad_sha256"]
