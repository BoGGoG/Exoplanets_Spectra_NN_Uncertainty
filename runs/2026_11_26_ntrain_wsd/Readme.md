# 2026-11-26: N_train scan with the fixed schedule (slice 006 B)

Control arm of the slice 005 N_train scan (`runs/2026_11_26_ntrain_scan`, cosine) with the schedule chosen in stage 0 of the 12 h queue, constant epochs (150).
Only run if stage 0 chose constant_decay. N = 1k, 3k, 10k, 30k × seeds 0–2 (`data.subset_seed` = `train.seed`); full N = the stage-0 run and
`runs/2026_11_26_hold_out/out/full_b0_seed{1,2}`. Started by `runs/2026_11_26_hold_out/queue12h.sh` (stage 5).
Question (Butter et al. 2026, Sec. 3.3): σ_stat ∝ 1/√N with σ_syst flat? Are the members over-confident at small N with this schedule too?
