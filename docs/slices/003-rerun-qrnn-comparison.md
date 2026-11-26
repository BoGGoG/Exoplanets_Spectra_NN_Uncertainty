# 003: Rerun QRNN comparison
Status: **parked** (Marco, 2026-11-26) | Created: 2026-11-11 | Depends on: 001

## Goal
Answer the question of `runs/2025_10_02_QRNNComp`: does the QGRU or the own QRNN beat a classical GRU?
Use the fixed QGRU (quantum weights actually trained).

## Plan
- [ ] Rerun QNN_07 (fixed QGRU), QNN_06, QNN_07_NoQ with identical settings, at least 3 seeds each
- [ ] Optionally make the ablations fair (same tanh*pi mapping and q-noise) and parameter-matched
- [ ] Report test NLL/RMSE per target in RESULTS

## Definition of done
- Table with mean ± std over seeds in RESULTS; a short conclusion in STATE.

## Log
