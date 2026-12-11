"""Apply the step 3 reading rules (docs/slices/011-realistic-generator.md) to the evaluations of one batch.

    python runs/2026_12_09_atmo_deepsets/read_rules.py [first|step3|dec200]

Q1 calibration (G, sets A and ariel): 1D coverage within ±3 pp of 68.3 % and ±2 pp of 95 % for every parameter, joint 68.3 % within ±3 pp.
Q2 cost of binning independence (ariel, G vs SP): ΔNLL ≤ 0.1 and RMSE ratios ≤ 1.05 → no cost; ≤ 0.3 and ≤ 1.15 → small; else large.
Q3 upper limits (G, set A, lowest third of each log X): cov68 within ±5 pp and |mean pull| ≤ 0.2. Reported twice: grouped by the true value
(information) and by the predicted value (the rule since the amendment of 2026-12-09, Marco's OK: an exact posterior fails the first).
Seeds on different sides → unclear.
"""

import json
import sys
from pathlib import Path

import numpy as np

RUN = Path(__file__).parent
TAG = sys.argv[1] if len(sys.argv) > 1 else "first"
PRE = {"first": "first_", "dec200": "dec200_"}.get(TAG, "")  # step3 = the unprefixed (200k stable-phase) runs
NAMES = ["T", "log_H2O", "log_CO2", "log_CH4", "log_CO", "log_NH3"]


def ev(name):
    return json.loads((RUN / f"out_{PRE}{name}" / "eval" / "summary.json").read_text())["sets"]


def hist_tail(name):
    h = [json.loads(l) for l in (RUN / f"out_{PRE}{name}" / "history.jsonl").read_text().splitlines()]
    n = len(h)
    a, b = h[int(0.8 * n) - 1]["nll_ensemble"], h[-1]["nll_ensemble"]
    return a - b  # drop over the last 20 % (positive = still improving)


def verdict(vals):
    vals = set(vals)
    return vals.pop() if len(vals) == 1 else "unclear (seeds disagree)"


G = {s: ev(f"g_s{s}") for s in (0, 1)}
SP = ev("sp_s0")
out = []

# Q1
q1 = []
for s, e in G.items():
    ok, notes = True, []
    for st in ("A", "ariel"):
        c68, c95, j68 = np.array(e[st]["cov68"]), np.array(e[st]["cov95"]), e[st]["chi2_cov"]["68.3"]
        for j, n in enumerate(NAMES):
            if abs(c68[j] - 0.683) > 0.03 or abs(c95[j] - 0.954) > 0.02:
                ok = False
                notes.append(f"{st} {n}: 68 % {c68[j]:.3f}, 95 % {c95[j]:.3f}")
        if abs(j68 - 0.683) > 0.03:
            ok = False
            notes.append(f"{st} joint 68 %: {j68:.3f}")
    q1.append("calibrated" if ok else "miscalibrated")
    out.append(f"Q1 G s{s}: {'calibrated' if ok else 'miscalibrated'}" + ("" if ok else "  [" + "; ".join(notes) + "]"))
out.append(f"Q1 verdict: {verdict(q1)}")

# Q2
q2 = []
for s, e in G.items():
    dnll = e["ariel"]["nll"] - SP["ariel"]["nll"]
    ratio = np.array(e["ariel"]["rmse_rel_prior"]) / np.array(SP["ariel"]["rmse_rel_prior"])
    v = "no cost" if dnll <= 0.1 and ratio.max() <= 1.05 else "small cost" if dnll <= 0.3 and ratio.max() <= 1.15 else "large cost"
    q2.append(v)
    out.append(f"Q2 G s{s}: ΔNLL {dnll:+.3f}, RMSE ratio G/SP {np.round(ratio, 3).tolist()} → {v}")
tail = hist_tail("sp_s0")
out.append(f"Q2 verdict: {verdict(q2)}" + (f"  (SP still improving: val NLL −{tail:.3f} over the last 20 % → equal budget only)" if tail > 0.05 else
                                         f"  (SP val NLL change over the last 20 %: {-tail:+.3f})"))

# Q3
for key, label in (("strata", "by true value (information)"), ("strata_pred", "by predicted value (rule, amended)")):
    q3 = []
    for s, e in G.items():
        ok, notes = True, []
        for n in NAMES[1:]:
            st = e["A"][key][n][0]
            if not (abs(st["cov68"] - 0.683) <= 0.05 and abs(st["pull_mean"]) <= 0.2):
                ok = False
            notes.append(f"{n[4:]} {st['cov68']:.2f}/{st['pull_mean']:+.2f} (n={st['n']})")
        q3.append("Gaussian head enough" if ok else "non-Gaussian head next")
        out.append(f"Q3 {label} G s{s}: {'pass' if ok else 'fail'}  [cov68/pull, lowest third: " + "; ".join(notes) + "]")
    out.append(f"Q3 verdict {label}: {verdict(q3)}")

# information
for s, e in G.items():
    out.append(f"info G s{s}: RMSE/prior sd ariel {np.round(e['ariel']['rmse_rel_prior'], 3).tolist()}, merged NLL {e['merged']['nll']:+.2f} vs ariel "
               f"{e['ariel']['nll']:+.2f}; D flagged ariel {e['ariel']['D_frac_flagged']:.2f}, C {e['C']['D_frac_flagged']:.2f}, C2 {e['C2']['D_frac_flagged']:.2f}; "
               f"Spearman(D, error) A {e['A']['D_err_spearman']:.2f}")
out.append(f"info SP: RMSE/prior sd ariel {np.round(SP['ariel']['rmse_rel_prior'], 3).tolist()}, NLL ariel {SP['ariel']['nll']:+.2f}, merged {SP['merged']['nll']:+.2f}")
text = "\n".join(out)
print(text)
(RUN / f"rules_{TAG}.txt").write_text(text + "\n")
