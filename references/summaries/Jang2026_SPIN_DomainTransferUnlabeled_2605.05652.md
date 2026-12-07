# Jang et al. 2026: Information-preserving domain transfer with unlabeled data in misspecified SBI (SPIN)

Jang, Jeong, Choi, Kim. arXiv:2605.05652 (v2).
PDF: `../papers/sbi/Jang2026_SPIN_DomainTransferUnlabeled_2605.05652.pdf`. Summary written 2026-12-03 (abstract, benchmark section read).

## In one sentence
Uses **unlabelled, unpaired real observations**: simulated observations are translated to the real domain and back, with the simulator labels
used to preserve parameter-relevant information (cycle-style), so marginal alignment does not wipe out what the parameters do.

## Benchmarks
- SIR, pendulum (synthetic), Causal Chambers wind tunnel and light tunnel (controlled real). **No spectra, no astronomy**: calibration for transit
  spectra is not established.

## Relevance for us
- Plan appendix: the only option if no labelled real planets exist; caveat stays (distribution alignment can remove a real population difference).
