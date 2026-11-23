# Rearranging the same rule reverses an architecture advantage {#architecture-encoding}

**A CNN is not restricted to locally shared rules, but benefits when the input exposes the relevant neighborhood.** This experiment compares an MLP with a small one-dimensional ConvNeXt-style network, then applies a fixed permutation to input and output positions. The rule and available information stay the same; their presentation changes.

The framework interpretation is that architectures distribute parameter-measure mass differently over functions, potentially changing function volumes and Neural K orderings. **This resembles different programming languages or codes: being able to express the same function does not give it the same relative cost.** Sample-transition orderings can therefore reverse across tasks or encodings, without requiring a universally most data-efficient architecture. These training comparisons are compatible with that interpretation, but optimization also affects the thresholds, so curves alone do not determine exact volumes.

## Unseen questions after fitting the training set

The task is one step of Rule30 on a 16-bit ring, with 384 training inputs. A question is correct only if all 16 output bits match. Three seeds explored the budget; five fresh dataset/initialization pairs confirmed the result.

| Layout | MLP test exact accuracy | CNN test exact accuracy |
|---|---:|---:|
| Original neighborhood order | 81.25% ± 2.60% | 99.98% ± 0.03% |
| The same fixed shuffle | 81.25% ± 2.60% | 36.50% ± 7.57% |

All confirmation runs fit every training answer with BCE below 0.001. At 8,192 training inputs, both architectures reach 100% test exact accuracy under both layouts in the three pilot runs. The shuffled CNN's small-data disadvantage is therefore not evidence that its function class excludes the rule or that learning is impossible.

![Architecture comparison under two layouts]({{assets}}figures/architecture.png)

## The sample threshold reverses as well

| Condition | MLP operational transition | CNN operational transition |
|---|---:|---:|
| Ordered Rule30 | 456–480 inputs | 288–312 inputs |
| Fixed-shuffle Rule30 | 456–480 inputs | 1,040–1,048 inputs |

Success requires perfect training classification, BCE≤0.001, and validation exact accuracy≥95% for three consecutive evaluations in all three seeds, within 6,000 updates. These are finite-budget transition ranges, not exact critical constants; nearby sample sizes are not strictly monotone.

For the MLP, the permutation can be absorbed by reindexing the first and last layers. Paired initializations use that correspondence, so its near-invariance is expected. The CNN retains a fully connected readout rather than excluding non-translation-equivariant targets.

## Addition: compare the encoding as well as the architecture

The same 8-bit-plus-8-bit addition task, 2,048 inputs and five paired repetitions:

| Layout | MLP | CNN |
|---|---:|---:|
| Corresponding digits in two channels | 91.90% | 99.44% |
| Interleaved digits in one channel | 91.91% | 96.65% |
| Eight A bits followed by eight B bits | 91.90% | 91.53% |

The last two CNNs have identical shapes and parameter counts; only layout changes. Interleaving wins in all five pairs. The two-channel reference also changes input shape and readout size. The layout effect remains after jointly reducing learning rates and increasing budgets. A precise threshold for the concatenated CNN was not established because some larger-data runs still failed to fit fully.

**This is behavioral evidence of architecture-dependent preferences, not a new measurement of Neural K ordering.** Sample requirements under a fixed encoding, model, and optimization budget are not identical to static complexity. The result complements E33's existing static comparisons.

## Method discussion: distances between architectures {#architecture-distance}

One approach fixes common inputs, output encoding, each architecture's reference measure, and a common loss condition, then compares induced function or joint-output distributions P and Q on the same observation space. Weight vectors have different dimensions and parameterizations; their KL cannot simply be treated as an architecture distance.

| Method | Interpretation and limits |
|---|---|
| KL divergence | Average excess cost of encoding P outcomes using Q; directional, potentially infinite under support mismatch, and not a symmetric metric |
| Jensen–Shannon distance | The square root of standard JS divergence is a symmetric, bounded metric, including for disjoint supports |
| Total variation, TV | The largest probability difference for a common event; it does not distinguish functions differing in one output bit from those differing in many |
| Wasserstein distance | Define a ground distance between functions, such as output Hamming distance on common inputs, then minimize the cost of transporting probability mass |

See [Endres and Schindelin (2003)](https://research-repository.st-andrews.ac.uk/handle/10023/1591) for the JS metric and [Berkeley lecture notes](https://www.stat.berkeley.edu/~jsteinhardt/stat260/notes/lect15.pdf) for TV and Wasserstein. These are possible methods, **not new architecture-distance measurements**. Per-input predictive marginals are a cheaper comparison but lose joint-output correlations. Complexity rank correlations on a finite rule panel are also only similarity proxies. Any resulting distance is conditional on the task, measure, and precision, not an intrinsic unique distance between architectures.

Protocol: two 128-wide GELU/LayerNorm MLP layers; a CNN with three one-dimensional residual blocks and a global readout; AdamW without weight decay, batch 256. Input IDs separate train, validation, and test. Labels and permutations were exhaustively checked; original code and results remain unchanged. [Numbers and provenance]({{assets}}results.json) · [Source snapshots]({{assets}}sources.zip)
