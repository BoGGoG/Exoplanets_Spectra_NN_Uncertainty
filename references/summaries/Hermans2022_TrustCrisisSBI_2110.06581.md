# Hermans et al. 2022: A trust crisis in simulation-based inference?

Hermans, Delaunoy, Rozet, Wehenkel, Begy, Louppe (Liège, Vienna). TMLR 11/2022; arXiv:2110.06581 (v3).
PDF: `../papers/sbi/Hermans2022_TrustCrisisSBI_2110.06581.pdf`. Code: github.com/montefiore-ai/trust-crisis-in-simulation-based-inference.
Summary written 2026-12-24 from the main text (appendices not read).

## In one sentence
Large coverage study: **every** tested SBI algorithm (NPE, NRE, their sequential versions, SNL, ABC) can give overconfident posteriors, most at small
simulation budgets; **averaging five networks raises the coverage** but does not guarantee it.

## Setup
- 7 benchmarks (SLCP, Weinberg, spatial SIR, M/G/1, Lotka–Volterra, stellar streams, gravitational waves), at most 3 inferred parameters.
- Budgets 2^10 to 2^17 (1,024 to 131,072) simulations; 5 networks per budget, 100 epochs; coverage from ≥ 5,000 unseen simulations.
- Measure: expected coverage of highest-posterior-density regions. "Conservative" = coverage ≥ nominal level.

## Results
- No method is conservative on all benchmarks. Worse at small budgets, but a large budget is no guarantee either.
- **Deep ensembles (5 members, posteriors averaged): coverage consistently larger than the average single network**; it grows with the ensemble size.
  An ensemble can still be overconfident.
- **Bagging (bootstrap) does not always help**; suggested reason: each member sees fewer distinct simulations.
- Amortized methods tend to be more conservative than sequential ones, and only for them is a coverage test affordable.

## Limitations
- The simulator is assumed correct and the test spectra come from the training prior: **no test off the training data** (stated: "orthogonal to our work").
- Coverage is an average over the prior and says nothing about a single posterior. Low-dimensional parameters only.

## Relevance for us
- **Idea 1, hypothesis H4** (one flow overconfident at small N, ensemble repairs most of it) is largely answered here for general SBI, at exactly our budgets
  (10^3 to 10^5). For us it is a check in a new field, not a new result.
- Their gap (no off-data test) is the part of idea 1 that stays open.
- The bagging result fits our finding that bootstrap diversity did not help (slice 008).
