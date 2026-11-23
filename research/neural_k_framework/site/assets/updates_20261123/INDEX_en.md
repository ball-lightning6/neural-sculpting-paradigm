# From supervision to noise detection: November research update

What changes when the same task uses a different input layout, an intermediate training hint, or the model's own predictions as new targets? This update focuses on controlled comparisons. **Five additions extend existing experiments; two distinct questions receive new IDs. A continuation run does not become a new experiment by itself.**

## Choose a question

| Question | Main observation | Read |
|---|---|---|
| Can rearranging the same information reverse an architecture's advantage? | CNN needs fewer samples for ordered Rule30, but MLP needs fewer after a fixed shuffle; addition layout also matters | [E33: architecture and encoding]({{root}}experiments/e33.html#architecture-encoding) |
| Why teach intermediate steps when direct learning already works? | Supervising step 3 of a six-step Rule110 task advances learning in three paired runs | [E16: intermediate supervision]({{root}}experiments/e16.html#rule110-intermediate) |
| Can structured extra constraints shorten delayed generalization? | Three same-quotient runs reach 99% on original test questions within 2,500–3,000 steps | [E31: same-quotient inputs]({{root}}experiments/e31.html#same-quotient) |
| Does Gaussian weighting manufacture the complexity ordering? | Cross-measure and fixed-norm controls support broad orderings while local responses remain distinct | [E37: norm response]({{root}}experiments/e37.html#norm-response) |
| How should disagreement between sampling and training be interpreted? | A within-SGD baseline contextualizes per-image disagreement; matching mean accuracy is weaker than matching distributions | [E36: within-SGD baseline]({{root}}experiments/e36.html#sgd-self-comparison) |
| Why study the candidate distribution if low-loss solutions exist? | Separate representability from typical weighted or sampled predictions, and inspect per-example loss under label noise | [E39: MNIST and noise]({{root}}experiments/e39.html) |
| Can a model benefit from its predictions without new true labels? | Self-training helps; loss-based masking helps further, beyond an equal-size random masking control | [E40: pseudo-label filtering]({{root}}experiments/e40.html) |

## What these additions establish

**Representability, successful learning, and speed are different questions.** The architecture comparison includes larger-data capability checks. The direct Rule110 baseline also eventually learns well: intermediate hints are useful beyond rescuing an unsuccessful learner. Neither experiment measures Neural K directly, so its sample threshold or update count is not a complexity measurement.

**Extra constraints can come from known structure or from a model's predictions.** Same-quotient mixing adds no new original-task labels. Pseudo-label training does not use the new examples' true labels. Both nevertheless change the objective, input coverage, or sample weighting. The former uses a historical baseline; the latter uses paired branches with the same parent state and update budget.

**High loss is a diagnostic, not a definition of noise.** A correct but difficult example may have high loss, and an incorrect label can become confidently memorized. E40 ranks relative losses and masks only selected bits of new pseudo-labels. Original true labels remain intact.

## How MNIST volume evidence is handled

Deep-tail runs with discrepancies of thousands of bits are not presented as evidence or converted into precise volume ratios. The completed 1,000-example comparisons consistently place mislabeled cases at higher cost, but stronger sampling budgets still change estimates. The small effect of deleting 50 true-labeled examples remains unresolved. E39 separates these exploratory observations from independently recomputed prediction and loss statistics.

## Evidence and checks

E39 also discusses [joint compression and incremental sample cost]({{root}}experiments/e39.html#conditional-code-cost), connecting *Language Trees and Zipping* (2002) to conditional coding, cross-entropy/KL, algorithmic mutual information, and the distinct Neural K measure. This is related-work context, not a new experiment or a certificate of sampling accuracy.

E33 adds a [method discussion on architecture distances]({{root}}experiments/e33.html#architecture-distance): architectures act as different reference languages whose induced distributions can be compared on a common observation space. KL, JS, TV, and Wasserstein are outlined; no distance measurement has been performed.

- [Curated numerical tables]({{assets}}results.json) and [source provenance with SHA256]({{assets}}provenance.json).
- [Lightweight evidence package]({{assets}}evidence.zip): bilingual accounts, tables, figures, and selected recomputation code; no model weights, SMC particles, or private conversations.
- [E36 prediction reanalysis]({{assets}}recompute_seed_baseline.py): reads the original result archive without retraining.
- [Earlier November update]({{root}}research-updates.html) and [all E01–E40 experiments]({{root}}experiments/index.html).

Each account starts with its question, comparison, and result before discussing scope. Text was prepared by AI from frozen research records and awaits author review. This website update runs no new training or sampling.
