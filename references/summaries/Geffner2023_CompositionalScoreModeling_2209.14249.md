# Geffner et al. 2023: Compositional score modeling for SBI (F-NPSE)

Geffner, Papamakarios, Mnih (UMass Amherst, DeepMind). ICML 2023; arXiv:2209.14249 (v3).
PDF: `../papers/sbi/Geffner2023_CompositionalScoreModeling_2209.14249.pdf`. Summary written 2026-12-24 from the main text (appendices not read).

## In one sentence
Train a diffusion model on **single** observations, add the learned scores at inference time, and sample the posterior given **any number** of observations.

## Method
- p(θ | x_1…x_n) ∝ p(θ)^(1−n) ∏ p(θ | x_j).
- Diffusing the joint posterior does **not** give a sum of scores for t > 0. They therefore define *different* bridging densities that do factorize:
  score = (1−n)(T−t)/T · ∇log p(θ) + Σ_j s(θ, t, x_j), exact target at t = 0, Gaussian at t = T.
- Because these are not the true diffused densities, the usual reverse diffusion is wrong; they sample with **annealed Langevin dynamics** (5–10 steps per noise level).
- PF-NPSE: train on small groups of up to m observations; trades simulations against accumulated error.
- Bounded priors: the score is undefined at the edges. They transform θ so that the prior is a standard Gaussian (alternative: learn the prior score).

## Results
- Gaussian toys, SIR, Lotka–Volterra; 10^3 to 3·10^4 simulations; up to 30 observations; squared MMD.
- F-NPSE or PF-NPSE best in most cases; small groups (m = 3–6) often beat both extremes. Errors accumulate with n.

## Limitations
Langevin step sizes to tune. Observations are **i.i.d. from one simulator**, not different instruments. No coverage test in the main text.

## Relevance for us
- Method for idea 2. Our case differs: two to four *different* observation types. This needs one network that knows the instrument, or one per instrument; the formula stays valid
  if the noise is independent given θ (inference).
- **Correct in the ideas note:** they do not "correct" the sum for t > 0, they change the bridging densities and the sampler. Later work without Langevin: Linhart et al. 2024 (arXiv:2404.07593).
- Our priors are bounded or follow a planet list: transform to a Gaussian or learn the prior score.
