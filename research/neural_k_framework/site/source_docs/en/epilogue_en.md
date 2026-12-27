# From Neural Compression to Intelligence in Large Language Models

Ning lent a book to Chuan.

From that sentence alone, you can probably answer several questions. Who had the book before? Who has it now? When the agreed date arrives, who should return it to whom? Swap the two names and the answers must change, even if the questions never use the word “lend”.

Why might a network trained to predict the next symbol learn enough to answer these questions? I think two conditions matter together: **language preserves relationships that people have discovered in the world, and neural networks can reuse those relationships across many predictions.** This is a hypothesis extending research on small networks, not a report of static sampling on a large language model.

## Two kinds of compression {#two-compressions}

The first takes place when someone describes an experience. Nothing in that sentence records the weight of the book, the light in the room or where the two people stood. Yet the verb “lend”, together with two people and an object, conveys a temporary transfer and an obligation to return the item. Those relationships tell us more about what might happen next than many details of the scene. The same concept works for an umbrella, money or a machine.

If people have already compressed their experiences, what is left for a model to compress? Each person described a particular event. Put together accounts, contracts, conversations and questions from many people and the same relationships recur in different settings. The second opportunity for compression lies in **what those texts have in common**. Distinguishing the current holder from the person entitled to ask for something back may cost less than remembering how each passage continues.

Language also records how people break problems down. Calculations, proofs, programs and corrections often include intermediate results. What serves as an explanation for a reader also supplies targets for next-symbol prediction. In our [experiments with intermediate supervision](supplementary/updates_20261106/scaffolding/README_en.md), providing intermediate states changed which solutions training could reach and how many examples some synthetic tasks required. Testing whether natural text plays a similar role would require comparing intermediate steps with an equal amount of other text.

Lossy descriptions have limits. If two possible worlds leave exactly the same clues in the available texts, the texts alone cannot reliably distinguish them. Mistakes, tacit assumptions and experiences that nobody recorded all constrain what a model can recover.

## What survives a change of names? {#renaming}

Apply one permutation $\pi$ to all vocabulary IDs. Each occurrence of the ID for “lend” moves to the same new ID. Change the training targets accordingly and decode with the inverse permutation. In a standard embedding lookup model, permute the input embedding rows, the vocabulary axis of the output and its bias, handling special symbols consistently. This gives a one-to-one map to parameters $\theta^\pi$. For every context $c$ and next symbol $v$,

$$
p_{\theta^\pi}(\pi(v)\mid\pi(c))=p_\theta(v\mid c).
$$

If the loss depends only on the corresponding predicted probabilities and the reference measure is invariant under this relabeling, **static volume is identical at every threshold**. This follows without retraining. Matching individual training steps would also require permuting the initialization and optimizer state and coupling the randomness. Simply giving a trained model a mismatched vocabulary does not meet these conditions.

A consistent change of names preserves all the relationships. Give each paragraph a different random dictionary without supplying the correspondence, and recognizing the same roles across paragraphs becomes a new problem. **IDs are arbitrary, but the relationships cannot be arbitrarily scrambled.** This is also a reason to distinguish a token from a concept.

Replacing subwords with characters or bytes changes the sequence length, the reach of a context and the prediction problem at each step. [CANINE](https://aclanthology.org/2022.tacl-1.5/) operates directly on characters in an encoder. [Byte Latent Transformer](https://arxiv.org/abs/2412.09871) dynamically groups bytes for language modeling. These results show that effective learning does not require one particular segmentation. They do not imply equal costs, and mean losses per token are not directly comparable across different token units.

## Suppose we could sample a low-loss network instantly {#static-test}

Fix an architecture, a reference measure $\mu$ on parameters, a tokenizer and a pretraining corpus $D$. Imagine an ideal sequential Monte Carlo (SMC) sampler that could instantly draw independent networks from the distribution conditioned on $L_D(\theta)\le\epsilon$. It follows no gradient descent trajectory and does not select samples by test performance.

Before sampling, define a capability $B$. For instance, use unfamiliar names and objects, exchange the roles of lender and borrower, and require the model to track those roles correctly across a new set of questions. Fix the prompts, decoding procedure and inference budget. Measure

$$
q_B(\epsilon)=
\frac{\mu\{\theta:L_D(\theta)\le\epsilon,\ B(\theta)=1\}}
{\mu\{\theta:L_D(\theta)\le\epsilon\}} .
$$

If the capability goes from rare to typical as the training loss threshold tightens, its prevalence under these conditions admits an explanation without specifying a gradient descent path. Conversely, if trained models often succeed while reliable static samples at matched loss rarely do, the reference measure, optimization path and additional training information deserve scrutiny. Zero conditioning mass or a sampler that misses major families of solutions cannot establish the absence of a capability.

Our [feature interventions](static_features_en.md#same-sign) pose a related question. Once the original answers are fixed, what survives a change in how we probe the model? In small networks we can measure those two things separately. We have not performed the proposed test on large language models. Even a successful static explanation would leave open how to find those networks with a practical compute budget.

As a first step, the [TinyStories comparison](tinystories_en.md#read) puts a small Transformer sampled from a prior alongside two conventional training procedures. It illustrates rudimentary language abilities at lower loss without equating a single-ancestor pool with the ideal sampler above.

## Back to the book

“Ning lent a book to Chuan” and “Chuan borrowed a book from Ning” put the names in different orders but imply the same direction of return. Swap the names in the first sentence instead, and most words stay the same while the direction reverses. Handling both changes tests what the model retained more directly than repeating the sentence does.

To study observable intelligent behavior, we can ask which relationships are worth retaining, which computations can be reused and why implementations with those properties might prevail under training constraints. This computational account need not assume consciousness as a necessary mechanism for the behavior. It does not settle whether subjective experience exists.

This research began with a question about how neural networks learn simple binary rules. Language models give us a second reason for surprise: **how much of the world's structure people leave for the next reader to use in a new situation when they describe one experience in a handful of words.**

[Algorithmic information and neural dialects](ait_connections_en.md#neural-dialects) · [Static volume and internal solutions](static_volume_en.md#shared-feasibility) · [Core theory](theory_core_en.md)
