# Dosovitskiy et al. 2021: An image is worth 16x16 words (ViT)

Dosovitskiy, Beyer, Kolesnikov, Weissenborn, Zhai, Unterthiner, Dehghani, Minderer, Heigold, Gelly, Uszkoreit, Houlsby (Google). ICLR 2021; arXiv:2010.11929.
PDF: `../papers/ml/Dosovitskiy2021_ViT_2010.11929.pdf`. Summary written 2026-12-03 (only the parts cited by the plan checked).

## In one sentence
A plain Transformer encoder on a sequence of embedded image patches + position embeddings; "similar to BERT's [class] token, we prepend a
learnable embedding", whose output passes through an MLP head for the prediction.

## Relevance for us
- The drawing convention of the plan's Fig. 5 c2 (patch/token embedding → + position → class token → L encoder blocks → MLP head = our output q).
