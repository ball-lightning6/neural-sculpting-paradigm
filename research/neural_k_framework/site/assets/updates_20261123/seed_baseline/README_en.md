# Compare SGD with itself first {#sgd-self-comparison}

In E36, low-BCE static sampling closely predicts a narrow CNN's mean test accuracy, yet per-image label frequencies differ. **How large is that difference compared with replacing one set of SGD initializations by another under the same protocol?**

This reanalysis reads old predictions without new training or SMC. Nine conditions each use 32 binary-MNIST training examples, BCE≤0.003, 2,048 test images, 128 SGD initializations, and four existing SMC pools.

## Difference in the frequency of predicting label 1

| Comparison | Mean absolute per-image frequency difference / percentage points |
|---|---:|
| 64 SGD seeds versus the other 64 | 4.22 |
| SMC versus a random 64 SGD seeds | 5.37 |
| SMC versus all 128 SGD seeds | 4.93 |

![Per-image disagreement and ensemble size]({{assets}}figures/seed_baseline.png)

The first row averages over every equal split of the existing 128 seeds; it is not a chosen split. A hypergeometric distribution gives each image's contribution exactly. The third row uses more SGD seeds and is not directly sample-size matched to the first. The second controls that difference: SMC–SGD disagreement exceeds within-SGD disagreement in all nine conditions.

## This is not the range of model accuracies

One statistic asks how many answers an individual model gets right; another asks how multiple models vote on one image. This page measures the latter. It needs no true test labels and does not mean that two models disagree on only 4.22% of images.

**Finite seeds already create several percentage points of frequency variation, but 4.22 cannot simply be subtracted from 4.93 or 5.37.** The comparisons concern different empirical objects, and SMC particles have dependence and potentially shared biases. This does not establish that SGD is static sampling or uniquely attribute the remainder to the optimizer.

The original mean-accuracy prediction error of about 0.74 percentage points remains valid; close mean accuracies and larger per-image differences can coexist. The historical account below retains the original G&C, low-loss, and training comparisons.

[Per-condition values]({{assets}}seed_baseline.csv) · [Recompute from the old archive]({{assets}}recompute_seed_baseline.py) · [Provenance and SHA256]({{assets}}provenance.json)
