# Simple for a network, simple for us?

Suppose someone rewrites a language model as millions of unambiguous logical rules. Given the same prefix, every word receives exactly the same probability. We can now read every rule. Do we understand why the model can speak?

This essay explores a conjecture. **For some tasks, distributed representation and computation may be efficient precisely because they need not divide knowledge into familiar human concepts and steps.** That freedom may matter both to simplicity bias and to the opacity of a model. Here “distributed” refers to information spread across components and their relations, not to the number of computers.

## How long is a program? {#length}

[Jiayi Weng's programming experiments](https://trinkle23897.github.io/beating-neural-nets/) pose a useful question. How far can we get by asking a powerful language model to write programs for ImageNet recognition or Go? One reported classifier learned 992 local patterns from training images, turned a picture into 239,072 numbers and fitted classification weights by ridge regression. The Go player took about 2,000 lines of C++ including search, plus 34.9 MiB learned from self-play. Such systems can be useful. How might they grow as the performance requirement rises?

Start smaller. Write a program a person can understand that handles English word order, character references and exceptions across a range of openings as well as a small story model does. A few rules might cover one kind of opening. How many more would a higher standard require? Would the program come to rely on many intermediate features, branches and mutually compensating coefficients? With a behavior tree or a decision tree, reading each branch still leaves the question of why the whole tree works.

One “magic number” does not make a representation distributed. But when many values matter only in combination and no one of them identifies the knowledge it contributes, **an explicit computation can carry implicit knowledge**. A mask's choice of connections or the wiring of logic gates can carry function alongside the remaining parameters. Conversely, compiling an explicit algorithm into neural weights, module by module, need not reproduce the division of labor that emerges in a learned network.

To compare description lengths, specify the permitted primitives, numerical precision, error and computational budget. Count coefficients, tables, external models and required calls as well. Matching a task score, faithfully reproducing a particular model and explaining why that model computes as it does are three different requirements. We suspect that for some tasks, demanding more human semantics at intermediate steps may sharply raise the description length or computation needed for the same performance. There is no reason to make this a law for all tasks.

## Generalization and opacity may share a source {#bias}

In his [ICML 2025 position paper](https://proceedings.mlr.press/v267/wilson25a.html), Andrew Gordon Wilson argues that the success of overparameterization and phenomena such as double descent are not unique to neural networks. Many model classes can retain a rich range of possibilities while favoring simple solutions consistent with the data. This is a soft inductive bias. **The connection below is our hypothesis, not Wilson's conclusion.**

Suppose ten decisions require some of the same computation. We might name it and make it a subroutine. But if each decision needs a slightly different part, the most economical sharing may have no clean boundary. Different combinations can reuse the same activations. One layer can do a little more to reduce the discrimination required of the next, changing even the representation passed between them. This is the freedom at issue in [computational reuse](static-features.html#joint) and [coordination between layers](static-volume.html#coordination). Balancing pressure does not mean giving every layer equal work.

If reuse lets many parameter settings solve the task, that family of implementations may have low static cost under a specified measure. Yet the more roles a structure serves, the harder it can be to give it one stable meaning that can be altered in isolation. Imposing clean module boundaries may remove the sharing itself. Robustness to perturbations in hand-designed modules need not restore this freedom to coordinate.

There is no contradiction in a network favoring simple implementations that people find hard to follow. **Large static volume, short encoding and human readability are different criteria.** Distributed computation neither guarantees simplicity bias nor accounts for every instance of it. Which architectures, data and measures can make the economical solution for a network different from the transparent one for us?

## What happens to the bias without matrix multiplication? {#dual-reference}

“Copy the middle bit” and “copy the leftmost bit” seem equally simple to us. Do they look that way to a network?

We put together a **two-reference network** as a demonstration. We made no attempt to beat conventional neural networks on speed, parameter count or accuracy. We wanted to replace a familiar computation while keeping the ability to combine many local judgements and reuse a signal in several places. Which properties would remain?

Each unit learns two references $a,b$. Given a set of inputs $x$, it compares two distances:

$$
h(x)=\log\!\left(1+\sum_i |x_i-b_i|\right)-\log\!\left(1+\sum_i |x_i-a_i|\right).
$$

Inputs closer to $a$ get positive scores and those closer to $b$ get negative scores. The next layer compares patterns of these scores. We simply add the votes for each answer. The model uses no weighted inner products from input to readout. Training still uses backpropagation and AdamW, including scalar multiplication and division.

**Can it learn?** Starting from raw pixels, 3 independently initialized runs averaged **97.70%** on the MNIST test set. In the first model, keeping just 1 random vote per class gave 41.10% accuracy on average. Keeping 8 gave 91.32%, and using all 16 gave 97.47%. On a separate task, we trained the network on a 30-bit ring, showing it only the initial state and the state two steps later. For each of Rule 30 and Rule 110, all 3 runs predicted all 4,096 unseen strings correctly. Training covered all 32 local inputs. The test was whether it could reuse them in new combinations.

**Which rules appear before training?** We initialized the cellular automaton network 65,536 times without training. The central output can see only 5 nearby bits, so evaluating 32 inputs gives its entire truth table. To exclude the effect of predicting a constant, consider just the 6,629 draws with equally many positive and negative outputs. In **846 draws (12.76%)** the output exactly copied or inverted a single bit. Under a uniform distribution on balanced truth tables the same 10 rules together would have a probability of about one in sixty million.

![The three local windows that feed the central output, above the number of exact copies or inversions of each bit. Repeated functions count once per initialization.](assets/interpretability/windows_en.png)

The center bit appears in 3 windows, each outer bit in just 1. Copying or inverting the center occurred 456 times, compared with 26 for the leftmost bit. **Changing a word in the instruction changes the routes available to the signal in the network.** This ordering fits the wiring, but the path counts alone do not predict these frequencies.

The two-reference network is still a neural network in the broad sense. It shows that learning, reuse and a preference for certain simple rules can coexist without matrix multiplication. We suspect that **other systems of distributed representation and computation may also exhibit properties often attributed specifically to neural networks.** Which rules they favor depends on the input representation, wiring and parameter distribution. This does not establish that the initialization bias explains MNIST generalization or that all distributed systems share the same bias. [Derivation and experiment details](assets/interpretability/guide_en.md) · [Data and code](assets/interpretability/evidence.zip)

## Nothing to see in a single unit {#xor}

For a four-bit input, let $A,B$ be the first two bits and set $C=A\oplus B$. Each of three hidden bits has an arbitrary truth table of 16 rows. Fix the readout to $A=U\oplus V$, $B=V\oplus W$, $C=W\oplus U$. Every correct implementation can be written as:

$$
U=R,\qquad V=R\oplus A,\qquad W=R\oplus C.
$$

Any table $R$ works. Choose $R=B$ and the hidden bits are $B,C,A$, each with a ready-made name. Alternatively, take $R$ to be the third input bit. Under uniform inputs, no single hidden bit tells us anything about the entire target triple. Yet the three XOR operations recover all the answers.

We can count the cost of one demand for interpretability. There are $2^{16}=65{,}536$ equally weighted correct implementations. Require a one-to-one correspondence between the hidden bits and the three targets, allowing permutation and negation. With the fixed readout, only $R=B$ and its complement survive. For each hidden bit to be statistically independent of the entire target, choose two of the four rows for each fixed $(A,B)$ on which to set $R=1$. There are $\binom{4}{2}^4=1{,}296$ such choices. Many other implementations fall between the two cases.

The network size is unchanged. Imposing the direct semantic constraint leaves a fraction $2/65{,}536$, adding 15 bits of conditional static cost. [Exhaustive enumeration](assets/interpretability/check.py) checks the count. These are not 15 extra storage bits. Nor is direct correspondence the only definition of interpretability. The example itself has a short global explanation: failing to name each unit does not preclude explaining the relations among them.

## Which kind of explanation is in question? {#translation}

We can test whether a unit responds to circles. When that signal supports “wheel”, when it supports “clock face” and when it counts against a category depend on other signals and downstream connections. Knowing what activates every neuron still leaves open how the network uses those activations.

We question a stronger expectation: that refining local explanations will eventually let us assemble a complete, faithful, compact symbolic account in human concepts. **A rough semantic correspondence need not be a low-resolution version of an exact one.** If two states given the same name lead to different answers in some downstream context, our name lost useful information. Restoring all those distinctions might eventually require describing almost the whole network again.

This leaves room to study local mechanisms, intervene on them and discover testable macroscopic laws. We suspect that in some systems there simply is no compact program waiting to be translated line by line. Reorganizing a function into readable modules may amount to designing a different system rather than revealing the original one.

## Can we take knowledge out of reasoning? {#knowledge}

In his [cognitive core proposal](https://x.com/karpathy/status/1938626382248149433) and a [2025 interview](https://www.dwarkesh.com/p/andrej-karpathy), Andrej Karpathy imagined smaller models retaining problem-solving strategies while memorizing less trivia and looking things up as needed. He also noted that having to look up everything would hinder thought and that a core still needs some basic knowledge. That practical goal differs from a stronger claim: that an existing model contains a general reasoning mechanism fully detachable from all domain knowledge.

In December 2026, Cale developer shonu [tried to carve such a core out of Qwen4-35B-A3B](https://x.com/shonuudle/status/2135200646123209096). The initial figure of roughly 97% referred to MoE expert neurons, not all model parameters. The [2.96B prototype's model card](https://huggingface.co/parkingsoman/Qwen4-35B-A3B-3B-Reasoning-Core-BF16) notes some successes but also reports 0/69 on the project's stricter coding and logic battery. The [5.9B version](https://huggingface.co/parkingsoman/Qwen4-35B-A3B-5.9B-Reasoning-Core-MLX) retains a separately counted n-gram table and passed 3/6 on a set of unseen tasks. The two sets of results do not belong to one model.

In [an update a few days later](https://x.com/shonuudle/status/2136609707129196853), the author turned to the metaphor of a library of circuits, extracting [specialists](https://github.com/ParkingSoman/Cale_Experimentation) from the same network using different examples. He still sought general mechanisms for consulting documentation, checking answers and recovering from mistakes. These exploratory, self-reported results cannot settle whether knowledge and reasoning can be separated.

Mathematics poses a harder case. Storing a theorem in a database and thinking of it when faced with a seemingly unrelated problem are different abilities. A mathematician may suddenly see an algebraic expression as a geometric distance. The rest of the proof might be short. Is the connection that suggested geometry knowledge or reasoning? **Mathematical knowledge itself may be a vast computational structure, and reasoning a way in which that structure operates.** Separating a proof checker from a theorem library does not show that we can also extract the ability to discover proofs without losing efficiency.

## Why can we do things we cannot put into words? {#cognition}

Someone may instantly know whether a sentence sounds natural, yet be unable to state the grammar rules and how every exception was weighed. Perhaps they have not examined their judgment closely enough. Or perhaps this knowledge works quickly in part because it was never organized into rules one can recite.

Intuition may be more than logic awaiting articulation. We turn some intuitions into reasoning we can check and communicate. With practice, a chain of reasoning becomes a relation we see at a glance. To borrow an analogy from psychoanalysis, bringing previously unnoticed connections into awareness may involve recoding them. It can clarify a problem without guaranteeing that all mental activity can be made explicit without loss. This is a conjecture about cognition, not a theory of brain function deduced from neural networks.

The trade-off changes with the task. Tables can store independent facts exactly. Cellular automata and binary addition admit very short programs. Board games can combine position evaluation with explicit search. Writing, diagrams and formal logic let people handle problems that intuition alone finds difficult. No representation is best for every task.

The [static language-model experiment](tinystories.html) asks why networks under similar constraints can exhibit similar abilities. Here we ask whether every internal computation of each network can be translated into human-readable steps. These questions need not have the same answer. **We might understand why an ability is common without being able to tell a short, lossless story about every implementation.**

[Neural dialects](ait-connections.html#neural-dialects) · [Logic gates and simplicity bias](static-volume.html#logic-gates) · [Feature interventions](static-features.html#same-sign)
