"""WASP-39b predictions of the two 2025 PyTorch ensembles of Table 1 of BinningIndependent.tex for the two TauREx-binned files.
The files store their 52 values in TauREx's order (descending wavelength); they are put on our ascending bins here (Sec. 2 of the plan).

Same pipeline as notebooks/WASP39b_rebinning.ipynb: 52 values -> drop bin_00 -> each member -> undo the target scaling ->
ensemble mean. As a check of the pipeline, the stored 2025 predictions (wasp39b_predictions*.npy) are reproduced first
(linear interpolation, and the TauREx files as they were fed in 2025).

Run from the repo root with the pennylane env (torch + lightning):
    PYTHONPATH=. ~/miniconda3/envs/pennylane/bin/python docs/plans/predict_wasp39b_reversed.py --root <checkout with data/ and runs/>
Writes docs/plans/figures/wasp39b_predictions_2026_12_02.json.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from source.models.Model01 import Model_Lit
from source.utils import var_names

# Target scaling of the 2025 runs (copied from the notebook / source/inference/wasp39b_inference_ensemble.py).
SCALER_MEAN = np.array([1190.83726355, -6.00609932, -6.50023774, -5.99933525, -4.49630322, -6.49604898])
SCALER_VAR = np.array([4.40644566e05, 3.00482659e00, 2.08444992e00, 3.02831506e00, 7.46910864e-01, 2.07242987e00])

ENSEMBLES = {
    "noise-free (2025_09_10/ensemble_3)": (
        "runs/2025_09_10/out/ensemble/ensemble_3",
        "wasp39b_predictions/wasp39b_predictions.npy",
    ),
    "input noise 0.05 (2025_09_15_InputNoise/ensemble_2)": (
        "runs/2025_09_15_InputNoise/out/ensemble/ensemble_2",
        "wasp39b_predictions/wasp39b_predictions_model_trained_noisy.npy",
    ),
}


def predict(models, spectrum_52):
    x = torch.tensor(np.ascontiguousarray(spectrum_52, dtype=np.float64), dtype=torch.float32).unsqueeze(0)
    mus = []
    with torch.no_grad():
        for m in models:
            mus.append(m(x[:, 1:])[0].cpu().numpy()[0])  # drop bin_00, as in 2025
    mus = np.array(mus) * np.sqrt(SCALER_VAR) + SCALER_MEAN
    return mus.mean(axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True, help="checkout that holds data/ and runs/")
    ap.add_argument("--out", type=Path, default=Path("docs/plans/figures/wasp39b_predictions_2026_12_02.json"))
    args = ap.parse_args()

    reb = args.root / "data" / "wasp_39b_rebinning"
    files = {
        "taurex_simple": "obs_wasp39b_rebinned_taurex_simple.npy",
        "taurex_flux": "obs_wasp39b_rebinned_taurex_flux.npy",
    }
    spectra = {k: np.load(reb / f, allow_pickle=True).astype(np.float64) for k, f in files.items()}
    linear = np.load(reb / "obs_wasp39b_rebinned_leonardo.npy", allow_pickle=True).astype(np.float64)

    torch.manual_seed(0)
    result = {"files": {k: f"data/wasp_39b_rebinning/{f}" for k, f in files.items()}, "targets": list(var_names), "ensembles": {}}
    for label, (run_dir, stored_rel) in ENSEMBLES.items():
        ckpt_dir = args.root / run_dir / "models" / "ckpt"
        models = []
        for p in sorted(ckpt_dir.glob("*.ckpt")):
            m = Model_Lit.load_from_checkpoint(checkpoint_path=p, map_location="cpu")
            m.eval()
            models.append(m)
        stored = np.load(args.root / run_dir / stored_rel, allow_pickle=True).item()

        # Pipeline check: the stored 2025 predictions are reproduced (inputs exactly as fed in 2025).
        check = {"linear": predict(models, linear)}
        for k, s in spectra.items():
            check[k] = predict(models, s)
        max_dev = {k: float(np.max(np.abs(v - stored[k]["mus_mean"]))) for k, v in check.items()}

        out = {"n_members": len(models), "pipeline_check_max_abs_dev_vs_stored_2025": max_dev, "predictions": {}}
        out["predictions"]["linear"] = check["linear"].round(3).tolist()
        out["predictions"]["spectres"] = np.asarray(stored["spectres"]["mus_mean"]).round(3).tolist()  # 2025 value
        for k, s in spectra.items():
            out["predictions"][k] = predict(models, s[::-1]).round(3).tolist()  # TauREx order -> ascending wavelength
        result["ensembles"][label] = out

        print(f"\n{label}: {len(models)} members; pipeline check, max |dev| vs stored 2025: " + ", ".join(f"{k} {v:.2g}" for k, v in max_dev.items()))
        print(f"{'input':<26}" + "".join(f"{v:>10}" for v in var_names))
        for k, v in out["predictions"].items():
            print(f"{k:<26}" + "".join(f"{x:>10.2f}" for x in v))

    args.out.write_text(json.dumps(result, indent=1))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
