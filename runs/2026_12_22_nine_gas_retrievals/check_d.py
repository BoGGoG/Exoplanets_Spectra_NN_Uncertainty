"""Slice 018, step 10: is the truth inside the retrievals' intervals as often as it should be? CPU, seconds. Run from the repo root:
    python runs/2026_12_22_nine_gas_retrievals/check_d.py [set ...]        default: the three instrument sets; only complete sets

T and the nine gases; errors with the planets as units (the parameters of one planet are not independent).
Corrected coverage: all sets share the same 100 planets, so an unusual draw of true values shifts every set. For every parameter, a correct posterior predicts the chance that the
truth lies in the central 68 % of the *prior*; on average truth minus prediction is 0. Its actual value (the luck of the draw) is taken out by regression."""
import sys
from pathlib import Path

import numpy as np
from scipy import stats

OUT, P = Path(__file__).resolve().parent / "out", 0.6827
LOW, HIGH = np.array([300.0, *[-9.0] * 9]), np.array([3000.0, *[-3.0] * 9])
pct = lambda v: f"{100 * v.mean():.1f} +- {100 * v.std() / np.sqrt(len(v)):.1f}"  # noqa: E731

for name in sys.argv[1:] or ("D_ariel", "D_nirspec_prism", "D_soss_g395h_lrs"):
    f = [dict(np.load(OUT / name / f"planet{i}_live250_seed0.npz")) for i in range(100)]
    assert all(bool(x["finished"]) for x in f)
    q, visible = np.array([x["quantile_of_truth"][:10] for x in f]), np.array([bool(x["visible"]) for x in f])
    central = lambda u: np.abs(u - 0.5) < P / 2  # noqa: E731
    hit, unit = central(q), lambda v: (v - LOW) / (HIGH - LOW)
    truth = central(unit(np.array([x["truth"][:10] for x in f])))
    luck = (truth - np.array([x["weights"] @ central(unit(x["samples"][:, :10])) for x in f])).mean(1)
    miss = (hit - P).mean(1)
    corrected = P + miss - (miss @ luck) / (luck @ luck) * luck
    at_truth = np.array([-0.5 * (((x["clean"] - x["y"]) / x["sigma"]) ** 2).sum() for x in f])
    rank = [x["weights"][x["logl"] < t].sum() for x, t in zip(f, at_truth)]
    print(f"{name}: 68 % interval {pct(hit.mean(1))} (visible {pct(hit[visible].mean(1))}, others {pct(hit[~visible].mean(1))}); 90 %: {pct((np.abs(q - 0.5) < 0.45).mean(1))}\n"
          f"  true values in the central 68 % of the prior: {pct(truth.mean(1))}; luck of the draw {pct(luck)}; corrected 68 % interval {pct(corrected)}\n"
          f"  rank of the truth's likelihood: uniform with p = {stats.kstest(rank, 'uniform').pvalue:.2f}; {np.mean([x['seconds'] for x in f]) / 60:.1f} min per planet, "
          f"effective samples {np.median([x['n_eff'] for x in f]):.0f} (least {min(x['n_eff'] for x in f):.0f})")
