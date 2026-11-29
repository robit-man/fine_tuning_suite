# Sources and interpretation

- Thinking Machines Lab describes a trained three-pass Mini and a separate variable-loop research checkpoint. Its N-Hop Lookup uses five answer choices. This suite uses 26 output labels for the original lookup comparison. [Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/)
- Goodfire found that a cross-pass writer feature sharply changes after the third pass in fixed Mini. It motivates inspecting the coda boundary and changing the computation at an explicit boundary. [Interpreting Inkling 2 Mini](https://www.goodfire.com/research/interpreting-inkling-2-mini)
- Neural algorithmic reasoning uses edge and execution-state supervision to teach graph algorithms. This experiment trains its source and destination representations and each intermediate traversal state. [Neural Execution of Graph Algorithms](https://arxiv.org/abs/1910.10593) · [CLRS Algorithmic Reasoning Benchmark](https://proceedings.mlr.press/v162/velickovic22a.html)
- Parallel pointer composition motivates the powers-of-two execution mode. Serial and jump modes use the same trained read and write weights. [Transformers, Parallel Computation, and Logarithmic Depth](https://proceedings.mlr.press/v235/sanford24a.html)
- LoopFormer motivates pass- and budget-conditioned message gates, and controlled work on recurrent-depth transformers reports both depth extrapolation and degradation from excessive loops. [LoopFormer](https://arxiv.org/abs/2602.11451) · [Loop, Think, & Generalize](https://arxiv.org/abs/2604.07822)

The hardened evaluation uses fresh graph seeds and exact answer identities.
A single-edge counterfactual only counts as a success if both answers are
correct. The token aligner gives the learned component field positions. The
values themselves come from the backbone's hidden states. The result concerns
structured relation-following in the stated input grammar and output protocol.

## Moving from relations to evidence-guided reasoning

The [research dossier](../../.aiwg/research/reports/inkling-adapter-reasoning/README.md)
indexes 18 primary sources, a proposed adapter architecture and a matched
experiment. It starts with ordinary repository issues where changing a
real diagnostic outcome should change the model's next action. Later
tests examine abstract rule induction and learning that survives restart.

The [evidence and skill pilot](../inkling-evidence-state/README.md) tests the
first operation from that design on executable pairs and held-out coding
tasks. It compares a learned recurrent reader, exact structured evidence,
and ordinary model generation.
