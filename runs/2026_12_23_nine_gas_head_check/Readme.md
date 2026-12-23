# Slice 019: which posterior shapes must the head represent? (2026-12-23, CPU, 10 s)
`head_check.py` -> `out/result.txt`, `out/result.json`. KL between the 018 set D retrievals (three finished sets) and the best fit of simple families. Method: docstring; result: slice 019, "Measured for this plan".
`ar_head.py` -> `out/ar_result.txt`, `out/ar_result.json`, `out/ar_D_*.npz` (read by `notebooks/slice_019_design.py`): prototype of the autoregressive mixture head, ten outputs, fitted per planet to the retrieval samples.
Took 9 min on 16 cores (three sets one after the other); needs only the finished D sets.
