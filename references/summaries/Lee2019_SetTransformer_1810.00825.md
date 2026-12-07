# Lee et al. 2019: Set Transformer

Lee, Lee, Kim, Kosiorek, Choi, Teh. ICML 2019 (PMLR 97); arXiv:1810.00825.
PDF: `../papers/ml/Lee2019_SetTransformer_1810.00825.pdf`. Summary written 2026-12-03 (abstract and Sec. 3 read).

## In one sentence
Attention-based permutation-invariant set encoder: self-attention blocks (SAB), induced-point attention (ISAB, cost O(nm) with m inducing points)
and **pooling by multihead attention (PMA)**: k learned seed vectors attend to the set, replacing sum/mean pooling.

## Relevance for us
- The "attention pooling" variant of our Transformer encoder (c2); ISAB is one way to keep cost linear in the number of bins.
