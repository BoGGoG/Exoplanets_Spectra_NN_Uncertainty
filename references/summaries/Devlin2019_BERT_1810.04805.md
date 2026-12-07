# Devlin et al. 2019: BERT

Devlin, Chang, Lee, Toutanova (Google). NAACL 2019; arXiv:1810.04805.
PDF: `../papers/ml/Devlin2019_BERT_1810.04805.pdf`. Summary written 2026-12-03 (only the parts cited by the plan checked).

## In one sentence
Bidirectional Transformer encoder pre-trained by masked-language modelling; a special **[CLS] token** is prepended to every input and its final
hidden state is used as the summary of the whole sequence for classification.

## Relevance for us
- Origin of the "learned summary token" in our Transformer encoder (Fig. 5 c2 of the plan). Masked pre-training is also the idea behind
  token dropping in Dingo-T1.
