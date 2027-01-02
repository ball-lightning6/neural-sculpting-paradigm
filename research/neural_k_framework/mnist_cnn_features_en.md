# Can static sampling predict how a CNN reads handwriting?

Some writers put the top loop of an 8 to the left. Others make the lower loop narrow. Which small patch would most hinder recognition if we blacked it out? **Given the architecture, a parameter prior and a training loss constraint, static samples predict how SGD and Adam models respond on average to individual handwriting. The networks need not use matching channels in the same way.**

[Earlier experiments](static-features.html) predicted the effect of reversing readout signs on a five-bit switch and compared representations in a single-hidden-layer MLP. Here we turn to a two-layer convolutional network. We reuse the architecture and 2,000 training images from [E39](experiments/e39.html), draw new samples and reserve fresh handwriting. We do not assume a unique mapping between neurons across networks.

![Four ways to write an eight and their residual occlusion effects](assets/mnist_cnn_features/handwriting_en.png)

*Figure 1: The first four eights in the occlusion panel, in draw order. Numbers are row IDs in the original MNIST training file. Each cell is one occlusion location after removing the average response for that digit and the local ink direction. Red and blue indicate relatively high and low effects. Maps have unit norm and share a color scale. A and B use independent pools at two sampling budgets.*

## Two prespecified holdout checks {#forecast}

With a layerwise Gaussian prior, sequential Monte Carlo (SMC) estimates the relative frequency of networks conditional on mean cross-entropy (CE) ≤ 0.01 over all training images. No trained endpoint initializes sampling. The same architecture and images alone can produce similar responses. We therefore specified two comparisons after removing simple explanations. If the residuals did not outperform untrained networks, or occlusion did not beat mismatching within digits, we would not claim prediction of handwriting details.

We excluded pixel duplicates of training or official test images from the remaining official training file. We drew 1,000 distinct images, 100 per digit, split into two panels of 500. We fixed the first 20 images per digit in each panel. On these fresh images, we sealed the static predictions and row IDs before loading the stored training endpoints for scoring. Earlier exploration used other images and older pools; this was not a first blind test.

1. **Internal representation.** On 200 images from the first panel, compare the similarity of each pair of images in layer 2. Project the centered, normalized Gram matrix away from pixel and class templates. Which images still resemble one another inside the network after accounting for input and label similarity?
2. **Input intervention.** On 200 images from the other panel, black out each of 25 patches of size 9×9 and measure the drop in the true-class logit minus the mean of the other nine. Center and normalize over locations per image, average across networks, subtract the mean map for each digit and project out local ink. Patches can overlap. Their effects do not add up to independent stroke contributions.

Here we **average across models before comparing directions**. For representations we take the cosine between flattened matrices. For occlusion we average per-image spatial cosines. Split halves compare odd and even starts of the same optimizer. These values are neither accuracies nor fractions of variance explained.

| Check | Training target | SMC A | SMC B | Untrained | Split-half training |
|---|---|---:|---:|---:|---:|
| Second-layer residual | SGD | 0.659 | 0.661 | 0.258 | 0.931 |
| Second-layer residual | Adam | 0.793 | 0.795 | 0.314 | 0.950 |
| Occlusion residual | SGD | 0.856 | 0.854 | 0.031 | 0.968 |
| Occlusion residual | Adam | 0.828 | 0.826 | 0.032 | 0.966 |

Both budgets beat the controls for both optimizers but fall short of the repeatability within training. Removing the mean untrained representation as a third template leaves cosines of 0.631 to 0.632 for SGD and 0.772 to 0.773 for Adam. Shifting maps by one within each digit gives −0.021 to −0.013. Across the four combinations, resampling entire pools and training starts 1,500 times gives minimum pointwise 95% lower bounds of +0.332 for representation over untrained and +0.818 for occlusion over mismatching. [Holdout results](assets/mnist_cnn_features/prediction.csv)

## Can a response map identify the same handwriting? {#retrieval}

The following analyses are exploratory. Mix the 20 training-population residual maps for each digit. Given a static-population map, select the closest by cosine independently, with no global matching constraint. Both populations saw the same inputs. **This matches response maps, not digit labels.**

| Query | SGD matches / 200 | Adam matches / 200 |
|---|---:|---:|
| SMC A | 190 | 183 |
| SMC B | 189 | 185 |
| Pixel distance to training class means | 101 | 104 |
| Untrained networks | 18 | 18 |
| Uniform guessing, expected | 10 | 10 |

Pixel distance alone finds about half the matches. After also removing this post hoc control's response direction from both sides, the cosine remains between 0.779 and 0.816. Other shared input structure could still contribute. [Retrieval ranks](assets/mnist_cnn_features/extra_retrieval.csv) · [Pixel controls](assets/mnist_cnn_features/pixel_control.csv)

## Comparing individuals: six pairings {#pairs}

The same constraints allow different solutions, and channels can be permuted. Now **compare two networks first, then average over eligible pairs**. Compare SMC across pools only. Within each optimizer and across SGD and Adam, exclude shared starts. Agreement includes identical wrong answers and is distinct from classification accuracy.

![Six within-method and cross-method similarities](assets/mnist_cnn_features/pairs_en.png)

*Figure 2: Within-method pairs on the left, cross-method pairs on the right. Compare values within each row. The final row correlates per-image changes in the margin after replacing a channel in layer 2.*

Outside the SMC pair at 0.937, all five answer agreements are near 0.927 with no significant differences detected among them. Layer 2 residual similarity differs sharply: 0.884 within SMC, 0.303 within SGD and 0.321 within Adam. The SMC minus SGD within-method difference is 0.581 with simultaneous interval [0.521, 0.640]. The cross-method value of 0.353 for SMC and SGD exceeds 0.303 within SGD, but that does not establish equal distributions.

On the fixed panel we resample 12 + 12 pools by budget and 64 paired training starts jointly for SGD and Adam. The maximum absolute standardized deviation over 20,000 resamples yields approximate simultaneous 95% intervals. We cover 15 contrasts for each of nine metrics, with a separate correction for 300 contrasts over 20 channel metrics. Model pairs are not independent replicates. [Pair means](assets/mnist_cnn_features/mean_pairs.csv) · [135 contrasts](assets/mnist_cnn_features/contrasts.csv) · [Channel contrasts](assets/mnist_cnn_features/channel_contrasts.csv)

## Filters and activation maps {#channels}

![Filters, activation maximizers, real patches and spatial feature maps](assets/mnist_cnn_features/channels_en.png)

*Figure 3: The first model in each group, with a shared start for the SGD and Adam examples. Each filter on the left uses its own absolute peak for color. On the right, the first channel in layer 2 shows an activation maximizer, a real high-response patch and activation maps for two inputs. These examples are unaligned. The maximizer is a local result only.*

We match channels separately for quantitative tests. For centered first-layer filters we search all 24 permutations. For each layer we maximize total activation correlation with a one-to-one assignment on 200 images in the first panel and test that assignment on 200 images from the second. Only channel indices change, not signs. Reusing the panels makes this an exploratory check.

Layer 2 activation correlations are 0.401 between SGD and Adam, 0.455 and 0.477 for SMC versus each, and 0.291 and 0.302 for untrained networks versus each. Yet static and trained networks share only about 13% of their top 1% response locations. Average correlation need not imply precise local agreement. [Channel results](assets/mnist_cnn_features/channel_similarity.csv)

## Similar responses, similar reliance? {#interventions}

We fit the same ridge probe on 500 support images and evaluate on 500 other images. For interventions we keep the original head and either zero one channel or substitute the support-set mean at each location. We run the network again without fine-tuning. Drops below are percentage points averaged over channels and models.

| Group | First-layer probe | Second-layer probe | Second-layer zeroing | Second-layer mean replacement |
|---|---:|---:|---:|---:|
| Untrained | 82.83% | 77.50% | −0.01 | −0.03 |
| SMC A | 89.74% | 91.71% | 16.26 | 8.62 |
| SMC B | 89.75% | 91.72% | 16.44 | 8.74 |
| SGD | 88.32% | 89.16% | 7.83 | 4.24 |
| Adam | 88.30% | 89.16% | 5.64 | 2.72 |

Single-channel replacement hurts static networks more. Which images does it affect? Keeping the activation-based assignments fixed, correlations in per-image effects of layer 2 mean replacement are 0.200 between SGD and Adam but only 0.159 and 0.162 for SMC against each. **Networks can respond to similar strokes and use these responses differently.** This does not establish that a channel is necessary for the task. [Probes and ablations](assets/mnist_cnn_features/summary.csv)

![Attribution methods on the same input](assets/mnist_cnn_features/occlusion_en.png)

*Figure 4: These maps target the true-class logit, not the primary margin. Each map uses its own scale. Positive clipping leaves the Adam example with an all-zero Grad-CAM map, yet blocking the most sensitive patch lowers its logit by 16.78. About 26% of maps in this group were all zero, so Grad-CAM alone would be misleading.*

## Is one Gaussian scale sufficient? {#norms}

| Method | First-layer norm | Second-layer norm | Readout norm | Total whitened norm |
|---|---:|---:|---:|---:|
| SMC | 5.48 | 5.61 | 3.38 | 56.86 |
| SGD | 3.91 | 4.86 | 5.04 | 75.48 |
| Adam | 3.84 | 5.08 | 5.90 | 87.28 |

Norms are root mean squares, whitened using a common set of prior standard deviations where indicated. ReLU homogeneity allows a layer's incoming weights and biases to grow while the next layer's weights shrink proportionally, leaving outputs unchanged. This implies a necessary moment condition for a common Gaussian multiplier $s$. Let $H_l$ be the squared whitened norm including biases in layer $l$, and $W_l$ that of weights alone. Differentiating this loss-preserving change of variables, density and volume-element terms must cancel:

$$
s^2 = \frac{\mathbb E[W_2-H_1]}{184} = \frac{\mathbb E[W_3-H_2]}{1704}.
$$

Denominators are differences in parameter counts. The two implied multipliers are 0.995 and 1.000 for SMC, 1.105 and 1.648 for SGD, and 1.213 and 1.949 for Adam. A single scale cannot match both training moments. Norms can change without changing the function, so this does not attribute feature differences to norms. [Norms](assets/mnist_cnn_features/rms.csv) · [Moment tests](assets/mnist_cnn_features/balance.csv)

## Can initialization narrow the within-method gap? {#initialization}

![Independent scaling and partial sharing of initializations](assets/mnist_cnn_features/initialization_en.png)

*Figure 5: The vertical axis shows layer 2 residual similarity. The left panel changes initial standard deviations across layers. The right keeps each initial distribution fixed and varies correlation between starts. Horizontal positions are equally spaced experimental settings.*

At one quarter of the initial standard deviation, within-SGD similarity increases from 0.303 to 0.485 and within-Adam from 0.321 to 0.523. Fresh starts with independent shuffles show the same direction. But SMC versus SGD falls from 0.353 to 0.337. Greater similarity within a method need not mean greater similarity across methods.

We also crossed 16 parent starts with 8 batch orders. Sharing the entire start and varying only order raises layer 2 residual similarity to about 0.986, above 0.884 across independent SMC pools. Predictions still disagree on 1.73% of test images for SGD and 2.07% for Adam. Sharing changes the dependence between draws, not the marginal law of one endpoint. The 2,304 records include baseline reproductions and correlated repeats. [Initialization contrasts](assets/mnist_cnn_features/comparisons.csv) · [Reuse checks](assets/mnist_cnn_features/reuse_checks.csv)

## Sampling quality and limitations {#sampling}

The 2,410-parameter CNN uses two unpadded stride-2 ReLU convolutions with 4 and 8 channels and a linear head. V9 SMC runs 24 independent pools of 256 particles, 12 per budget. B doubles both the HMC paths per stage and the window after freezing the step size. Proposals use full training gradients and MH correction; this is not gradient-free. We take 32 fixed slots per pool for internal features and all 6,144 slots for test predictions and norms. SGD and Adam each use 64 starts and retain the first passing checkpoint checked every 10 steps, without selection by test performance.

| Method | Actual training CE | Official test accuracy | Mean surviving families | Mean K estimate (bits) |
|---|---:|---:|---:|---:|
| SMC A | 0.009920 | 94.307% | 1.67 | 1339.49 |
| SMC B | 0.009919 | 94.284% | 2.75 | 1334.88 |
| SGD | 0.009467 | 93.111% | N/A | N/A |
| Adam | 0.009477 | 93.132% | N/A | N/A |

Accuracy averages individual models on the official 10,000 test images. A common threshold is not a matched CE distribution. Doubling the budget barely changes the two main predictions but lowers estimated K by 4.61 bits, with a pointwise 95% interval for B minus A of [−6.35, −2.73]. Only 1 to 5 initial families survive per pool. We cannot count all particles as independent or claim exact sampling. [Pool audit](assets/mnist_cnn_features/pool_audit.csv) · [Budgets](assets/mnist_cnn_features/budget.csv)

**The static conditional distribution captures some reproducible features and responses to interventions.** It does not recover every trained solution or establish a unique or most economical implementation. The contributions of training paths, prior choice and finite sampling to the discrepancies remain unresolved.

## Reproduction {#reproduce}

[Download the source](assets/mnist_cnn_features/source.zip) to reconstruct splits from public MNIST, sample, train, select endpoints and analyze them. The original runs used an RTX 5090 for sampling and an RTX 3080 for training. For this release we recomputed statistics from archived weights without repeating the complete GPU runs.

[Download the evidence](assets/mnist_cnn_features/evidence.zip) to recompute cosines and retrieval directly from population responses with NumPy and redraw all five figures. [Field guide](assets/mnist_cnn_features/guide_en.md) distinguishes prespecified checks, follow-ups and resampling procedures.
