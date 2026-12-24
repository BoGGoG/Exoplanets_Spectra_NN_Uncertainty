# Steger et al. 2024: Repulsive last-layer ensembles, repulsion at unlabeled points

Steger, Knoll, Klein, Fröning, Pernkopf (TU Graz, Levata, Heidelberg). arXiv:2412.15758 (v1).
PDF: `../papers/uq/Steger2024_RepulsiveLastLayerEnsembles_2412.15758.pdf`. Summary written 2026-12-24 from Secs. I–VII, VIII.A–C and IX (the other experiments and the appendix not read).

## In one sentence
**The method behind idea 3 already exists:** function-space repulsion is useless or harmful on the training data and works when applied to **unlabeled out-of-distribution inputs**
(or distorted training inputs); a shared network with many repulsive last layers is enough.

## Method
- Update as in D'Angelo & Fortuin 2021 / Wang 2019 (attraction by the likelihood, kernel repulsion between member predictions), but the kernel is evaluated on
  separate **repulsion samples** x_rep: another image set, or training images with shuffled patches.
- One base network + 10 (toy: 30) linear heads instead of full networks; can be added to a trained network.

## Results
- Toy regression: a plain deep ensemble is confident far from the data, the repulsive heads spread out there.
- Image classification (MNIST variants, CIFAR): repulsion on training data gives no gain over heads without repulsion; with other images or patches the epistemic separation of
  ambiguous and out-of-distribution images improves (AUROC 96.2 → 99.5 %), accuracy unchanged.
- The gain carries over to out-of-distribution sets that were not used as repulsion samples.

## Limitations
They state it: if the repulsion samples do not cover the region of use, there is no gain. Regression only as a toy; no physical inverse problem; no target spectrum.

## Relevance for us
- **Idea 3 is not a new method.** Same diagnosis (training points are pinned by the labels) and same cure. Ours differs in: the points are the *target* spectra, regression with
  learned σ, calibration of the error bars as the measure, one kernel per target.
- Our slice 008 result ("the place matters") confirms their finding in a retrieval. Cite it wherever that result is shown.
- Cheap variant to consider: repulsive heads on a shared trunk instead of full networks.
