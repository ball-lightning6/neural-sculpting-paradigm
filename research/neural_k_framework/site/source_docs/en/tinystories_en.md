# TinyStories: What comes with lower loss?

A story begins, “Once upon a time, there was a little girl named Lily.” Must we teach a network subject–verb agreement to get a grammatical next sentence? Suppose we change even the usual gradient descent training procedure, keeping the architecture, reference measure for sampling, corpus and prediction task fixed. What will we see at comparable training loss?

Starting from random weights, we used sequential Monte Carlo (SMC) to favor small Transformers that predict the next token better. We trained other networks of the same architecture with SGD and AdamW. None received a separate reward for grammar, reference resolution or plot. **We want to see whether rudimentary language abilities appear along different routes as loss falls.**

## Give different networks the same opening {#read}

<!-- STORY_READER -->

With this opening, decoding seed 33 and temperature 0.4, the SMC sample at 6.00 still repeats “a a the He. and and”. At 3.80 it produces “She loved to play with her friends. She wanted to play with her friends.” At 3.35 it begins “She loved to play with her mom. One day, she saw a big tree. She was very excited.” Read further and the repetition, broken grammar and shifting characters are still there. SGD and AdamW also move from fragments to locally fluent prose. A few sentences cannot rank storytelling ability.

**Selecting an illustration.** The original previews used temperature 0.8. Later, at 3.35, we took one model per method, 6 openings and 3 decoding seeds, making 54 groups. Within each group we shuffled the 5 temperatures and hid the method and temperature. Three model reviewers split the groups, each group judged once on at most the first 60 whitespace-delimited words. The best mean rank went to 0.4, but its repeated word-trigram rate rose to 14.50% from 1.88% at 0.8. The default example was chosen after inspection. This was not independent human evaluation. All 5,850 continuations are available. Temperature changes decoding, not the scores below.

## What happens on unseen stories? {#performance}

We matched average cross-entropy on the training corpus (CE, in nats) and evaluated on 512 test stories never used for selecting steps. Look beyond the last row to how the three curves move together. **At the 8 consecutive levels from 4.60 to 3.35, the mean absolute difference in test CE between SMC and SGD was 0.0057 and the maximum was 0.0082.** Each method reduced its own test CE by about 1.18 over that span.

![Test performance and a context intervention at eight loss levels](assets/tinystories/performance_en.png)

*Figure 1. Training loss decreases from left to right. Each level shows all three methods. AdamW scores are averages over three individually evaluated runs, not ensemble predictions.*

Consider another test not explicitly specified by training loss. Replace the first 64 tokens of each story with the opening of another, keeping the next 32 original tokens as the targets. If the model ignored the opening entirely, the switch would not matter. At 4.60 the swap raised continuation CE by 0.102 for SMC and 0.090 for SGD. At 3.35 the penalties grew to 0.481 and 0.470. Predictions depend increasingly on context. That does not establish comprehension of the plot.

|Level 3.35|Train CE|Validation CE|Test CE|Next-token Top-1|Swap penalty|
|---|---:|---:|---:|---:|---:|
|SMC|3.35099|3.42828|3.45513|30.56%|0.481|
|SGD|3.35237|3.42392|3.44760|27.53%|0.470|
|AdamW mean|3.35124|3.40888|3.43410|29.50%|0.437|

Each of SMC and SGD had lower mean loss on exactly 256 of the 512 stories. Yet given the same true prefix, their first-choice tokens agreed only 51.46% of the time. **Similar averages allow different predictions.** That is also why one attractive continuation says so little about the whole model.

## Another resemblance in the vocabulary {#tokens}

The input and output share a token embedding table. Coordinate axes need not mean the same thing in two models, but we can compare how long the same token's vector is relative to the others in its table. Match all 1,205 non-special tokens observed in training by ID. The rank correlation of vector lengths between SMC and SGD rose from 0.021 at 7.00 to 0.627 at 4.60, 0.913 at 3.80 and **0.945** at the end.

![Rank of the same token's embedding length in different models](assets/tinystories/tokens_en.png)

*Figure 2. Each point is matched by token ID. The comparison requires no neuron alignment and concerns length ranks, not vector directions.*

Frequent tokens might rank high in both models. We formed 30 groups by training frequency without splitting ties, computed length percentiles within each group and then pooled them. The final SMC–SGD correlation was still 0.730. This post hoc check does not remove every frequency effect or measure semantics.

Why include SGD? With AdamW alone, the final overall correlations with SMC were only 0.065 to 0.078, although they reached 0.632 to 0.635 within frequency groups. **Which properties resemble the samples can change with the training procedure.** A preference of one optimizer need not characterize training in general. Learning rates, regularization and exposure to data also differed, so these comparisons do not isolate their individual effects.

## What did we actually sample? {#protocol}

We used 4,188 training stories from [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), giving exactly 1,000,000 scored targets. Validation and test have 512 stories each, with 119,050 and 122,549 targets respectively. Vocabulary size is 1,408 and the window is 256. The network has 4 two-head Transformer blocks of width 128 and 1,001,728 parameters.

**Static describes the target.** Starting from a Gaussian reference measure, we gradually increased a loss penalty to reweight, resample and move 16 particles. The moves use training-loss gradients, Hamiltonian proposals with momentum and an acceptance test. The sampler uses gradients, but it starts from the prior, not from models obtained by ordinary training. The training controls started from their own random initializations and inherited no sampled weights.

Specifically, we reweight the Gaussian measure by $\exp[-\beta\max(\mathrm{CE}-\tau,0)]$ and gradually increase $\beta$. The first 10 levels came from V9 ($\tau=3.35$) and the last 3 from V10 continuing the same pool ($\tau=3.00$) with the base algorithm selected. At the fork, all particles were still above 3.35, so the threshold change added the same constant to their log weights.

**Levels are not hard constraints.** We saved each level when the pool's weighted training CE first crossed it. At round 1,260 the pool mean was 3.34969; preselected particle 6 actually scored 3.35099. We ended the demonstration there without obtaining independent hard-conditioned samples. All levels had a single founding ancestor. The 16 slots are not 16 independent runs, and adequate mixing has not been established. Final test CE across all particles ranged from 3.4530 to 3.4561.

**Match the preselected particle's measured loss.** On each training run, we selected the nearest real update among those evaluated on the full training set. We never interpolated weights or selected by test performance or prose. SGD used no momentum and seed 20261224. AdamW used 20261224, 20261225 and 20261226. Across 13 levels, 10 SGD matches and 32/39 AdamW pairs were within 0.02; the rest are illustrative only. SGD was added after inspecting AdamW. The accompanying materials let readers check the samples and statistics, not reproduce the sampling run.

## What explanation does intelligence require? {#scale}

The [epilogue](epilogue.html#static-test) asks a thought experiment: if we could independently draw networks from a specified measure conditioned on satisfying a loss constraint, how often would we see an ability defined in advance? This demonstration takes one small step. We observed similar development of certain abilities and some similar internal structure. We have not measured how common those abilities are across the whole conditional distribution.

Our hypothesis is that when many relations in language can be reused across predictions, **networks exhibiting certain intelligent behaviors may be typical consequences of the architecture, measure, data and loss constraint together**. An explanation of observable intelligence along these lines need not assume that consciousness produces it. It says nothing about whether models have subjective experience.

Scale alone gives no boundary at which a static account must fail. Extending the hypothesis even to frontier language models seems natural and worth testing. Better sampling algorithms and more compute would allow comparisons across larger networks, richer datasets and independent pools. What would challenge the hypothesis is a reliable finding that, under matched conditions, training repeatedly produces an ability that is extremely rare under static sampling.

[Task complexity and sample requirements](rule-restrictions.html) · [Simple for a network, simple for us?](interpretability.html)
