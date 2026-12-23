"""Slice 019: the GPU probe fails unless the repeated run and the resumed run are both bit for bit equal to the first one."""

import argparse
import importlib.util
import json

import pytest

from .conftest import REPO


@pytest.mark.parametrize("resumed", (True, False))
@pytest.mark.parametrize("twice", (True, False))
def test_resume_gate(tmp_path, monkeypatch, twice, resumed):
    spec = importlib.util.spec_from_file_location("nine_probe", REPO / "runs/2026_12_23_nine_gas_training/probe.py")
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    equal = {"resume_again": twice, "resume_stopped": resumed}
    monkeypatch.setattr(probe, "child", lambda *_, **__: (3, None, ""))         # no training
    monkeypatch.setattr(probe, "compare", lambda x, y: dict(step=8, equal=equal[y.name], largest_relative_difference=0.0, nll_val=[0.0, 0.0]))
    a = argparse.Namespace(resume_steps=4, n_train=100, members=1, pool=500, tiny=True)
    if twice and resumed:
        probe.resume(a, tmp_path)
    else:
        with pytest.raises(SystemExit) as e:
            probe.resume(a, tmp_path)
        assert e.value.code == "Reproducibility/resume check failed"            # a text: exit code 1
    saved = json.loads((tmp_path / "resume.json").read_text())                  # written in every case
    assert (saved["same_run_twice"]["equal"], saved["stopped_and_resumed"]["equal"]) == (twice, resumed)
