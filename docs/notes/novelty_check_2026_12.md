# Novelty check of the paper ideas (2026-12-24)

Checks the ideas in `docs/notes/paper_ideas_sbi.tex` (2026-12-01) and the present any-binning direction.
Reading depth: **[F]** main text read · **[P]** parts read · **[A]** abstract only · **[T]** title only. *Inference* = my conclusion, not stated in a paper.
"Looks new" = not found in this search; it is not a proof. Summaries: `references/summaries/`.

## Verdicts at a glance
| Idea | Verdict | Closest work | Sure? |
|---|---|---|---|
| 1. Do amortized retrievals know what they do not know? | **partly done** | Heraty 2026 | medium |
| 2. One posterior from several instruments (compositional scores) | **looks new for exoplanets**, method exists | Geffner 2023; Viterbo 2026 | medium |
| 3. Repulsion at the target spectrum | **principle done in ML**, use in retrieval looks new | Steger 2024 | medium |
| 4. One network for any binning / instrument (slices 019, 020) | **looks new in the tested form, competitors close** | NEXONN, AmoRET 2026 | medium |

## Idea 1: held-out regions, flows vs. ensembles
**Done by others**
- General SBI, small budgets: Hermans 2022 [F] (all methods can be overconfident; 5-network ensembles raise coverage), Delaunoy 2024 [F] (Bayesian networks),
  DRO-NPE 2026 [F] (gradient penalty). **H4 is therefore a check in a new field, not a finding.**
- **Heraty 2026 [F]** (preprint, single author): brown-dwarf emission; coverage of 90 % intervals under wrong opacities: single flow 0.43, 3-flow ensemble 0.61; more training spectra make it worse.
- Tirapongprasert & Ho 2026 [F]: posterior networks fail at the edge of the training box; more data inside do not help (toys, cosmology).
- Ensembles in retrieval are not new: Cobb 2019 [F] (5 dropout networks), Aubin 2023 (ensembles of flows), Waehner 2026 [F] (5 ratio networks). None measures off-data calibration of the error bars.
- Grens 2026 [P]: ensemble disagreement ranks errors under a data-set shift, for light curve → spectrum.

**Still open (not found)**
- Held-out regions of **parameter** space (hot, gap, CO2) for transmission retrievals; error growth vs. error-bar growth; flow vs. Gaussian head on the same split.
- Shared bias that no ensemble reveals (H3); repulsive ensembles of flows; training-set-size scan in retrieval.

**Consequence:** still worth a paper, with the *held-out planets* and H1–H3 in front. Drop "nobody asks"; cite Heraty as the simulator-shift counterpart. Possible baselines: DRO-NPE, training beyond the edge.
**Why only medium:** many 2026 preprints; the one overlapping paper was found only through Semantic Scholar, so others may be missing.

## Idea 2: compositional scores for several instruments
**Done by others**
- Geffner 2023 [F]: the method, for repeated observations from **one** simulator. Improved by Linhart 2404.07593 [A], Touron 2510.15817 [A], Arruda 2505.14429 [A].
- Heterogeneous observations: Viterbo 2607.20725 [P] (stellar streams plus a rotation curve); Zaballa & Hui 2609.36950 [A] (different experimental conditions, misspecified simulator). **"Different observation types" is no longer new as a method.**
- Joint amortized retrieval of three instruments without composition: Vasist 2025, arXiv:2507.12264 [A] (Y dwarf, MIRI + GNIRS + WFC3, one NPE network).

**Still open (not found)**
- Any compositional-score or diffusion-posterior retrieval of an exoplanet; disagreement between instruments used as a misspecification test.

**Consequence:** new only as an application. A network that reads any set of points (idea 4) combines instruments directly and removes much of the need (*inference*).
What composition keeps: per-instrument posteriors, adding an instrument without retraining. Test it against the idea-4 network, not alone.

## Idea 3: repulsion at the target spectrum
**Done by others**
- **Steger 2024 [P]**: repulsion on training data is useless or harmful, repulsion at **unlabeled out-of-distribution inputs** works; same diagnosis as ours. Images, regression only as a toy.
- Relatives: DivDis 2202.03418 [A] (diverse predictions on unlabeled *target* data), D-BAT 2202.04414 [A], MOD 1906.07380 [A] (diversity over the input space, regression).

**Still open (not found)**
- Use at the observed target itself, for regression with learned error bars, judged by calibration; any use in retrieval or SBI.
- Our slice 008 already has a first result on simulated held-out planets; WASP-39b is not done.

**Consequence:** not a method paper. A "what helps" section, **citing Steger wherever slice 008 is shown** (our notes and code do not mention it yet).

## Idea 4: one network for any binning / instrument
**Done by others**
- NEXONN 2026 (summary of slice 007): tokens (λ, depth, σ), Transformer + flow, WASP-39b; **one model per data set**. The authors say generalization to other coverage or planets cannot be assumed.
- **AmoRET 2026 [F]** (Heim, …, Heng): one network, **six real planets**, fixed grid. Names the fixed binning as a limitation and **announces variable-length Transformers as the next step**.
- Same idea elsewhere: Dingo-T1 (gravitational waves), OmniSpectra, Universal Spectral Tokenizer 2510.17959 [A] (stars, galaxies).
- Exoformer 2026: Transformer retrieval; a conference abstract (EPSC2026-594) reports tests with missing wavelengths [A].

**Still open (not found)**
- One retrieval network tested on **binnings and instruments held out from training**, with bin width as input, compared with a sampler, with an ensemble.

**Consequence:** the most time-critical idea; two groups (Heng / Lueber, Majumdar) are one step away (*inference* from their outlooks). Lead with held-out layouts and calibration, not with "Transformer retrieval" or "one network, many planets".

## Other entries of the ideas note
- Conformal calibration: **no dedicated search done**; "not found" stays unconfirmed. General SBI has it (e.g. 2609.24419 [A]).
- Model comparison: now taken twice (FASTER, Waehner 2026).

## Corrections for `paper_ideas_sbi.tex` (not edited)
- **All seven arXiv IDs are right.** Missing authors of 2605.28516: Laplante, Hikida, Dellaporta, Briol, Bharti. EPSC2026-582 title: "Towards Scalable Exoplanet Atmospheric Retrieval with Hierarchical Flow Matching
  Posterior Estimation"; "hierarchical" = coupled flow equations for faster sampling, not hierarchical inference [A].
- Table 1, "?" entries:

| Paper | N_sim | Finite training data | Off the data |
|---|---|---|---|
| Cobb 2019 | 1e5 (13 channels) | ensemble of 5, no size scan | no |
| NEXONN | 2e6 per data set | no | discussed only |
| 2610.02245 | 28,000 training pairs | no | real WASP-39b failure, traced to a missing parameter |

- Aubin 2023, "off the data: no" is too strong: the challenge's test set came from a modified forward model, but only its score is reported.
- "None of the flow papers asks how much the posterior would change with another training run" is no longer true: Aubin and Heraty use flow ensembles.
- Idea 2: Geffner et al. do not give "corrections for t > 0"; they choose other bridging densities and sample with Langevin dynamics.

## Citing papers checked
OpenAlex: 85 records citing Vasist 2023; 24 for the Gebhard 2024 query (it mixed in two similarly named flow-matching papers). Semantic Scholar: 44 and 13; three new, all for Vasist.
Also scanned by title: papers citing Cobb 2019 (65, from 2023), Geffner 2023 (89), FASTER (17), Hermans 2022 (only those mentioning exoplanets, retrieval or brown dwarfs: 5).
Judged by title and abstract unless marked; those not listed are other fields or have no overlap by title.

**Overlap with an idea** (above): 2612.06445 AmoRET · 2611.23818 NEXONN · 2609.01665 Heraty · 2608.12470 Tirapongprasert · 2611.38159 Waehner · 2609.36950 Zaballa · 2607.20725 Viterbo · 2507.12264 Vasist 2025

**Related, no threat**
- 2610.02245 Chakravertty: amortized flow fails on real WASP-39b until R_p is inferred.
- Exoformer (10.1051/0004-6361/202558264): Transformer retrieval.
- Giordano Orsini 2025 (10.1109/access.2025.3594751; 10.3390/electronics14193833): flow matching on the Ariel challenge data, design choices.
- FASTER (10.3847/2041-8213/adc7aa): ratio estimation and model comparison, predecessor of AmoRET.
- 2609.04305 TNFlow: Transformer + flow for surfaces of trans-Neptunian objects.
- 2609.05599 POSTELLAR: diffusion model as a prior for stellar spectra.
- 2508.00076 Barbosa: CNN for reflected light; asks for better uncertainty calibration.
- 2601.02324 Roman; 2602.10330 Duque-Castaño: autoencoders for anomalies and denoising.
- 2608.23458 Grens: influence functions as error proxies for Ariel spectra.
- 10.1609/aaai.v40i47.41477 Moussa: Bayesian CNN and spectral Transformer for biosignature fluxes.
- 10.3847/1538-3881/ae78df Munsaket: random forest, filter ranking.
- 10.1051/0004-6361/202553882 Zeng: NPE for null depths.
- 10.1093/rasti/rzaf052 Davey: asymmetric errors in retrievals.
- 10.3847/1538-4357/ae1cc5 NEXOTRANS; 10.3847/1538-4357/addd06 Lueber: machine-learning retrieval / MCMC vs. random forest.
- 2611.27006 Liang: amortized inference improved by an AI agent; exoplanet *orbits*, not atmospheres.
- Reviews and theses: 2606.23766 Yakubu, 2604.09385 PlanetS, 2604.09152 Davoult, 2512.20685 Arruda (diffusion SBI), 2603.08947 Delaunoy (reliable SBI).

## Not checked
- NASA ADS (needs a login) and Google Scholar. Citation indexes lag: papers of the last weeks may be missing.
- Conference abstracts (only two EPSC 2026 ones), theses, Ariel Data Challenge write-ups, work not on arXiv.
- Appendices of the papers marked [F]; most citing papers beyond the abstract.
- Heraty and AmoRET are preprints; their numbers are not reproduced.
- **Repeat the arXiv search for ideas 1 and 4 before writing a paper.**
