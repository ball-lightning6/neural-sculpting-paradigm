# Can static sampling predict how a CNN reads handwriting?

Some writers put the top loop of an 8 to the left. Others make the lower loop narrow. Which small patch would most hinder recognition if we blacked it out? **Given the architecture, a parameter prior and a training loss constraint, static samples predict how SGD and Adam models respond on average to individual handwriting. The networks need not use matching channels in the same way.**

[Earlier experiments](static-features.html) predicted the effect of reversing readout signs on a five-bit switch and compared representations in a single-hidden-layer MLP. Here we turn to a two-layer convolutional network. We reuse the architecture and 2,000 training images from [E39](experiments/e39.html), draw new samples and reserve fresh handwriting. We do not assume a unique mapping between neurons across networks.

**Across loss levels**: [Generalization and features from 0.30 to 0.01](#loss-sweep) · [Shared starts](#sweep-init) · [Prediction differences and accuracy](#sweep-projection). The first part reports the original experiment at training CE ≤ 0.01.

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

## Follow-up: from 0.30 to 0.01 {#loss-sweep}

**As training loss falls, test accuracy rises for all three methods, but test cross-entropy first falls and then rises.** Does initialization leave a stronger imprint at higher loss? If so, does static prediction also differ more from training? The answers turn out to be different.

We replayed stored states from the same sampling and training runs. We had already seen the final level and some of the cross-level results when we proposed the initialization explanation. These are exploratory comparisons, not four independent replications. Training accuracy at 0.30 was already about 91%, so this range does not cover the entire process from random initialization.

| Training CE | SMC accuracy | SGD accuracy | Adam accuracy | Test CE: SMC / SGD / Adam |
|---|---:|---:|---:|---|
| 0.30 | 89.74% | 88.84% | 88.67% | 0.336 / 0.371 / 0.376 |
| 0.10 | 93.51% | 92.09% | 92.07% | 0.225 / 0.289 / 0.286 |
| 0.03 | 94.08% | 92.81% | 92.83% | 0.250 / 0.309 / 0.296 |
| 0.01 | 94.30% | 93.11% | 93.13% | 0.294 / 0.340 / 0.327 |

![Actual training loss, test performance, layer 2 readout and filter structure](assets/mnist_cnn_features/path_accuracy_en.png)

From 0.10 to 0.01, test accuracy gains about 0.79, 1.02 and 1.06 percentage points respectively, yet test CE rises by about 0.070, 0.052 and 0.041. This suggests overfitting by the test CE criterion, not declining classification accuracy. The minimum among the four observations is at 0.10, not necessarily the minimum of a continuous curve. Over the same interval, nearest-centroid accuracy on layer 2 falls from 83.76% to 83.24% for SMC and increases slightly for SGD and Adam.

**The same nominal level does not imply identical losses.** The first three levels are soft snapshots taken when weighted mean training CE in a pool first crosses a threshold. We retain the original weights within each pool and give pools equal weight. Only 0.01 uses a hard gate. SGD and Adam use their first observed passing checkpoints. At 0.30 the actual means are 0.2978, 0.2812 and 0.2848. After binning by actual CE on common support, SMC still leads by about 1.15 to 1.49 percentage points, but only 34 SGD and 33 Adam starts remain at the last level.

Reweighting the three soft snapshots back to their respective hard thresholds changes each accuracy by less than 0.02 percentage points. Average effective sample sizes based on weights alone fall to about 16, 10 and 13 per pool, before accounting for common ancestry. This sensitivity check on scalar metrics does not turn the following feature comparisons into hard-gate tests. [Means](assets/mnist_cnn_features/sweep_means.csv) · [Actual CE matching](assets/mnist_cnn_features/sweep_matched.csv) · [Pool diagnostics](assets/mnist_cnn_features/sweep_pools.csv)

## Which predictions improve? {#sweep-features}

Each cell gives SMC versus SGD, then SMC versus Adam. We retain the two residual measures above, averaging across networks before comparing directions. We combine the budgets as 24 equally weighted pools. For expensive comparisons we use the same 32 fixed slots per pool, renormalizing their original weights. The pooled endpoint therefore differs slightly from A and B reported separately above.

| Training CE | Occlusion cosine | Handwriting matches / 200 | Second-layer cosine |
|---|---|---|---|
| 0.30 | 0.767 / 0.749 | 154 / 148 | 0.732 / 0.804 |
| 0.10 | 0.789 / 0.762 | 173 / 168 | 0.644 / 0.776 |
| 0.03 | 0.841 / 0.812 | 186 / 181 | 0.649 / 0.787 |
| 0.01 | 0.856 / 0.828 | 190 / 184 | 0.660 / 0.794 |

![Mean directions and gaps adjusted for within-group similarity](assets/mnist_cnn_features/path_features_en.png)

**Predictions of sensitivity to local occlusion improve at each level.** From first to last, cosines rise by 0.089 and 0.079. With 5,000 resamples of pools and paired starts, approximate simultaneous 95% intervals across the four endpoint contrasts for two metrics and two optimizers are [0.075, 0.103] and [0.065, 0.094]. Untrained controls retrieve only 13 to 20 images. The gap in per-image answer agreement relative to within-group baselines also narrows between endpoints.

**The overall geometry of layer 2 does not follow that trend.** Last minus first is −0.072 [−0.126, −0.018] for SMC versus SGD and −0.010 [−0.047, 0.027] versus Adam. Using all 256 slots per pool changes the corresponding cosines by less than 0.0032 at every level. Predicting which stroke matters and predicting which images resemble each other in representation space are different questions.

![Residual occlusion maps for the same handwritten eight at four levels](assets/mnist_cnn_features/path_handwriting_en.png)

*The first eight in the original panel, row 33778. Columns show populations at different loss levels, not the trajectory of one particle.* [Budgets and controls](assets/mnist_cnn_features/sweep_population.csv) · [Retrieval](assets/mnist_cnn_features/sweep_retrieval.csv) · [Changes across levels](assets/mnist_cnn_features/sweep_motion.csv)

## Does greater cross-group similarity mean a smaller gap? {#sweep-channels}

We keep all six pairings: three within methods and three across methods. We compare only distinct sampling pools or training starts. Let $\Delta$ be the mean of the two within-group similarities minus cross-group similarity. This helps distinguish groups coming closer from networks becoming more concentrated. With optimal channel assignment it is descriptive, not a distance between full distributions.

![Activation correlations, channel interventions and probes at four levels](assets/mnist_cnn_features/path_channels_en.png)

Layer 2 activation correlation between SMC and SGD rises from 0.329 to 0.455, but within SMC it rises from 0.386 to 0.666 and within SGD from 0.340 to 0.389. Consequently $\Delta$ grows from 0.034 to 0.073. Against Adam it grows from 0.040 to 0.065. In contrast, occlusion residual $\Delta$ falls from 0.103 to 0.072 against SGD and from 0.110 to 0.086 against Adam.

Linear probes offer a different view. On frozen second-layer features, the SMC advantage over SGD and Adam shrinks from 3.79 and 4.10 percentage points to about 2.55. After replacing matched channels by their spatial means, per-image effect correlations remain below the SGD versus Adam comparison at all four levels. Easier readout need not mean identical use of the features. [Nine pairwise measures](assets/mnist_cnn_features/sweep_core_pairs.csv) · [Twenty channel measures](assets/mnist_cnn_features/sweep_channel_pairs.csv) · [Probes, ablations and attribution](assets/mnist_cnn_features/sweep_probes.csv)

## Does the imprint of initialization weaken? {#sweep-init}

This check **does not need SMC**. Unlike [sharing starts within one optimizer](#initialization), it compares the two original cohorts of 64 runs at fixed batch order. Matching SGD and Adam indices share initial weights. For each measure we subtract the mean over 4,032 different-start pairs from the mean over 64 same-start pairs:

$$
G_{\rm init}(\epsilon)=\frac{1}{64}\sum_i S_{ii}(\epsilon)-\frac{1}{64\cdot63}\sum_{i\ne j} S_{ij}(\epsilon).
$$

![Extra similarity from shared starts at four levels](assets/mnist_cnn_features/path_initialization_en.png)

The extra similarity declines at each step for the seven measures shown. In layer 2, same-start activation correlation falls from 0.879 to 0.858 while different-start correlation rises from 0.357 to 0.401. Their difference falls from 0.523 to 0.457. For answer agreement both groups increase, but different starts catch up faster. The advantage shrinks from 3.86 to 2.31 percentage points.

Using unrounded values, 26 of 29 measures decrease at every step. The three exceptions are Grad-CAM correlation on all maps, correlation on jointly valid maps and valid-map coverage. After simultaneous adjustment across 29 endpoint contrasts, all seven displayed first-minus-last intervals are above zero. This does not establish significance at every adjacent step, and correlated metrics are not independent replications. [Same and different starts](assets/mnist_cnn_features/sweep_initialization.csv) · [Endpoint contrasts](assets/mnist_cnn_features/sweep_endpoint_tests.csv)

These observations support a stronger imprint of initialization at higher loss for these measures. A smaller same-start advantage does not establish convergence to a static distribution. The dependence between two runs and the marginal law of one endpoint are separate questions. We did not count how many implementations the constraints eliminate in the full parameter space.

## How much of the prediction difference points toward accuracy? {#sweep-projection}

As an exploratory geometric diagnostic, form a matrix of frequencies for the ten hard answers on each test image. Subtract the static population from each trained population. Across the four levels, the cosine between these deviations is 0.907 to 0.928, or 0.782 to 0.827 when both starts and reference pools are split into disjoint halves.

Frequency differences sum to zero in each row, so the accuracy direction is the true-class one-hot vector minus 0.1 per component. The observed cosines with that direction range from −0.120 to −0.068. The projections are small but consistently negative, in line with SMC's accuracy advantage. Near orthogonality in high dimensions does not imply independence, and squared cosine is not the causal contribution of an optimizer. We measure total discrepancies, including possible effects of the prior, actual CE and sampling error. [Projections](assets/mnist_cnn_features/sweep_projection.csv) · [All slots at the endpoint](assets/mnist_cnn_features/sweep_projection_full_endpoint.csv)

## Reproduction {#reproduce}

[Download the source](assets/mnist_cnn_features/source.zip) to reconstruct splits from public MNIST, sample, train, select endpoints and analyze them. The original runs used an RTX 5090 for sampling and an RTX 3080 for training. For this release we recomputed statistics from archived weights without repeating the complete GPU runs.

For cross-level analysis, also retain `results/soft/` from sampling. Endpoint weights and ancestry in the main archive cannot recover earlier states. Follow README.md in the source package, then run `python evaluate.py sweep` after scoring the original experiment.

[Download the evidence](assets/mnist_cnn_features/evidence.zip) to recompute cosines and retrieval directly from population responses with NumPy and redraw all ten figures. [Field guide](assets/mnist_cnn_features/guide_en.md) distinguishes prespecified checks, follow-ups and resampling procedures.
