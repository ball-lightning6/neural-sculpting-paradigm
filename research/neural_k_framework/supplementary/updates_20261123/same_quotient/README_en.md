# Same-quotient inputs shorten delayed generalization without amplitude regularization {#same-quotient}

**The main aim is to extend a small original input space with more trainable examples and constraints, thereby filtering candidate functions more strongly.** The original arithmetic function is not replaced by an easier one. Instead, competitors that happen to fit the limited original questions must also satisfy an extended task.

The original task is modular division, not the remainder of ordinary division: find q such that `b*q ≡ a (mod 97)`, with nonzero b. The 9,312 original questions have a fixed split of 6,518 training and 2,794 test questions.

The new run preserves the original two-layer Power Transformer, initialization seeds, and optimizer settings. **It has neither amplitude regularization nor weight decay.** Only the mixed-input group was run anew. Its baseline is the earlier unregularized `ce_stable` run, not a concurrent rerun.

## Where the extra constraints come from

Two training questions with the same quotient are paired, excluding identical or opposite denominators. Their numerator one-hots are added, as are their denominator one-hots; the target remains the common quotient. Each distinct symbol has coefficient 1, with no division by 2. Original and mixed questions are trained together.

Superposing inputs from two same-quotient examples defines an additional task constraint. It supplies no original test labels and is not 210,000 independent new arithmetic facts. An exhaustive audit verifies quotient uniqueness for all 214,413 eligible mixed inputs, constructed only from training questions.

## Generalization appears early

| Seed | First perfect original training classification | First original test≥99% | First perfect original test | Last recorded original test accuracy |
|---|---:|---:|---:|---:|
| 0 | 2,000 | 3,000 | 12,000 | 99.89263% |
| 1 | 2,500 | 2,500 | 5,500 | 100.00000% |
| 2 | 3,000 | 3,000 | 6,000 | 100.00000% |

None of the three historical unregularized runs reached 99% original test accuracy by step 150,550. The mixed runs reach it in 2,500–3,000 steps. Comparisons use the same original-task metrics, not mixed-objective loss versus original-question loss.

![Mixed inputs and the historical unregularized baseline]({{assets}}figures/same_quotient.png)

The run was manually stopped at step 23,327. During the last 5,000 steps, seed 0 has 0–6 test errors and the other seeds have 0–1. Reaching 100% once is not permanently stable perfection. The test set was observed during training and entered the preset stopping condition, so it is not a final blind test untouched by decisions.

## Interpretation

The added inputs constrain behavior outside the original questions and may exclude competitors that fit only those questions. **The result supports changing the original task's learning dynamics through structured extra constraints, not a claim that the underlying arithmetic rule became simpler.**

The mixed group shows a **comparatively mild generalization gap**: training still leads, but held-out performance catches up relatively early. It lies between nearly synchronized learning with abundant data and pronounced grokking, where training loss is already very low while held-out performance lags for a long time before catching up. This intermediate behavior resembles the [earlier near-transition Rule30 experiment, whose gap first widened and then narrowed]({{root}}width-double-descent.html#post-fit-generalization-lag). Both losses can decrease while a gap develops; their rates and the time to catch up matter.

This supplies behavioral evidence for treating the original grokking task and the synthetic tasks within the same account: expanding constraints can produce a milder version of the learning process, without requiring a separate mysterious phenomenon. The comparison concerns progress and lag, not stepwise equality of losses or proof that the two loss-gap shapes and internal dynamics are identical.

Adding two symbols also changes input magnitude. Constraint expansion, scale, gradients, and feature learning were not isolated. No static volume was measured, and this does not establish that adding amplitude regularization would improve the result further. Historical evaluation schedules and job composition differ; no pure algorithmic wall-clock speedup is claimed.

Protocol: 455,424 parameters, 239-token vocabulary, width 128, four heads, two layers; Adam lr=0.001 with ten-step warmup and batch 512. Stable CE is mathematically the ordinary CE objective. No AMP, TF32, or gradient clipping. Three seeds share one question split, not three independent datasets.

Archive integrity, source fingerprints, original splits, and all mixed-input labels passed checks. Independent CPU FP64 forwards over all 9,312 original questions reproduce server error counts. [Numbers and provenance]({{assets}}results.json) · [Source snapshots]({{assets}}sources.zip)
