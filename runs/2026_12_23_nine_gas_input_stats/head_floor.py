"""Slice 019, follow-up review point 4 (2026-12-23): what the lower limit of the head's diagonal costs. CPU, seconds, no training.
p = Gaussian with the covariance L L^T of the retrieval samples (T, nine gases; prior-sd units), q = a Gaussian with the same mean that the head can make.
Loss = full KL(p || q) = 0.5 (|L_q^-1 L|_F^2 - d) - ln det(L_q^-1 L). Head: L_q = D U, D >= floor, U unit lower triangular, |U_ij| < 10.
    rows     D raised to the floor, U kept: rows of L scaled (the reviewer's reading)
    columns  D raised to the floor, all regressions of x_i on x_<i kept: columns of L scaled. D_i is the sd of x_i given x_<i, and q = prod q(x_i | x_<i), so this is
             the minimum of the KL under D >= floor: sum_i -ln r_i + (r_i^2 - 1) / 2, r = min(D / floor, 1) (the formula of the first version of this check).
             It is also the head's minimum if its U stays below 10, which is checked here for every planet.
Only the three development sets D (never D_random_snapped).   JAX_PLATFORMS=cpu $JPY <this file>"""
from pathlib import Path

import numpy as np

RUNS = Path(__file__).resolve().parents[1]
LOW, HIGH = np.array([300.0, *[-9.0] * 9]), np.array([3000.0, *[-3.0] * 9])
UMAX = 10.0


def kl(L, Lq):
    A = np.linalg.solve(Lq, L)
    return 0.5 * ((A**2).sum() - len(L)) - np.log(np.diag(A)).sum()


def largest_u(L):
    return np.abs(np.tril(L / np.diag(L)[:, None], -1)).max()


for name in ("D_ariel", "D_nirspec_prism", "D_soss_g395h_lrs"):
    Ls = []
    for i in range(100):
        f = np.load(RUNS / f"2026_12_22_nine_gas_retrievals/out/{name}/planet{i}_live250_seed0.npz")
        x, w = (f["samples"][:, :10] - LOW) / (HIGH - LOW) * np.sqrt(12), f["weights"] / f["weights"].sum()
        x = x - w @ x
        Ls.append(np.linalg.cholesky((x * w[:, None]).T @ x))
    print(f"{name}: smallest D {min(np.diag(L).min() for L in Ls):.1e}, largest |U| of the retrieval covariances {max(map(largest_u, Ls)):.1f}")
    for fl in (0.01, 0.003, 0.001):
        rows, cols, u = [], [], []
        for L in Ls:
            D = np.diag(L); Dq = np.maximum(D, fl); r = D / Dq
            Lc = L / D * Dq
            rows.append(kl(L, L * (Dq / D)[:, None])); cols.append(kl(L, Lc)); u.append(largest_u(Lc))
            assert np.isclose(cols[-1], (-np.log(r) + 0.5 * (r**2 - 1)).sum(), atol=1e-8)
        assert max(u) < UMAX and (np.array(rows) > np.array(cols) - 1e-9).all()
        print(f"   floor {fl:5.3f}: {np.mean([np.diag(L).min() < fl for L in Ls]):4.0%} of planets below it;  mean (max) nats:  rows {np.mean(rows):.3f} ({max(rows):.1f})   "
              f"columns = minimum {np.mean(cols):.3f} ({max(cols):.1f}), its largest |U| {max(u):.1f}")
