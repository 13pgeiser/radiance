# Qwen3.8-27B: KL-guided IQR-V3 quants (quant challenge entry, work in progress)

A set of Qwen3.8-27B quants, one at the top of each size class (nano, tiny, small, medium, large), built on
radiance's IQR-V3 computed trellis and steered at every step by the measure the challenge scores: the KL
divergence to the bf16 model on its own written tokens. The same pipeline makes every class, from the
checkpoint and the challenge's calibration data to a scored container.

This file is a placeholder while the work is in progress. Scores, recipes and checkpoint links come with
the finished entry.

## What is being explored

1. **KL-weighted calibration.** GPTQ fits each linear against a Hessian that mixes the challenge's input
   Gram with a Gram weighted by the KL's gradient at that linear's output, so the fit spends its accuracy
   where the KL is sensitive rather than where the activations are large.
2. **Bit allocation by predicted KL.** Each linear's KL is predicted at every width (2 to 8 bits) from a
   held-out set of KL-weighted Grams, and the widths are chosen by a greedy knapsack over each linear's
   convex hull of (bytes, KL), anchored on a measured container's size. One width a linear, so main's
   `gemm_iqr` serves the result unchanged.
3. **Head and embedding widths by measured KL.** The LM head and the embedding are probed at each class's
   size in main's own forms and given the width the measured KL pays for, the bits taken from the trunk.
4. **A row-weighted trellis search.** The trellis Viterbi chooses one path for the 256 rows of a column, so
   it can trade accuracy between rows; weighting each row's squared error by the KL's output weight
   (an encoder-only option in libquant, `tcq_hrow`) leaves the stored format and the GEMM as they are.
5. **Finer int8 activations.** Activation scales a 64 or 32 values instead of a 128, with a model plugin
   and GEMM variant to serve them: activations stay int8.
6. **Two-sided rounding.** Rounding against the output side's Gram as well as the input's.
7. **Error-propagating calibration.** Fitting each group of layers on the inputs the quantized model
   really feeds it (the earlier layers and the embedding already quantized, the activations through the
   engine's int8 quantiser) rather than on the bf16 model's, so a layer's rounding can cancel what the
   layers before it introduced and absorb the systematic part of the activation rounding.

## What the entry will contain

- A recipe for each class's container, and the calibration and allocation tools that make it.
- The libquant and plugin changes the chosen paths need, each with its tests.
- A link to each checkpoint on Hugging Face.
