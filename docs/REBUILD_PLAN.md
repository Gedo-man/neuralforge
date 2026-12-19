# NeuralForge: learn-by-building DL/ML plan

NeuralForge gets rebuilt from an empty folder, one concept at a time, with you writing the core of each piece and tests checking it. The current code stays saved as `legacy` and works as an answer key you open only after trying. The finished repo is both a working deep-learning library and a record of experiments you ran and can explain.

## Why rebuild instead of fix

The existing code was written faster than it was understood, so fixing it would teach little. Rebuilding in order means every later stage uses something you already built: the MNIST network runs on your autograd, the optimizer comparison runs on your network, and so on. Nothing appears that you skipped.

## How each stage works

1. **Concept first.** A short explanation with the maths in plain words and one small worked example.
2. **You write the core.** I set up the files, tests and plumbing, and leave the key 5 to 20 lines for you, marked `TODO(human)`.
3. **Tests check it.** Gradient checks and, from stage 3 on, comparison with PyTorch tell you immediately if it is right.
4. **One experiment, logged.** Each stage ends with a run whose numbers and plot are saved in `experiments/`, plus a few lines in your own words on what you learned.

## The stages

| # | Stage | You build | You learn | Logged result |
| --- | --- | --- | --- | --- |
| 0 | Foundations | NumPy warm-ups; numerical derivative | Derivatives, the chain rule, vectors and matrices in code | Numerical vs hand-derived derivative |
| 1 | Scalar autograd | `Value` class with add, mul, tanh and `backward()` | How a computation graph and reverse-mode differentiation work | Gradient of a small expression matches the numerical one |
| 2 | First learning | A single neuron, then a 2-layer network on 2D toy data | Loss, gradient descent, learning rate, decision boundaries | Training curve; plot of the learned boundary |
| 3 | Tensor autograd | `Tensor` with broadcasting, matmul, sum, mean, exp, log | Vectorised gradients, why broadcasting must be undone | PyTorch parity on every op |
| 4 | Classic ML on your engine | Linear and logistic regression | Train/validation/test splits, overfitting, regularisation, accuracy vs precision and recall | Logistic regression on a real tabular dataset vs scikit-learn |
| 5 | MNIST classifier | MLP, softmax cross-entropy, mini-batches, data loader | Generalisation, early stopping, weight initialisation | Test accuracy on MNIST, measured |
| 6 | Optimisers | SGD, momentum, Adam, AdamW, learning-rate schedules | Why Adam adapts per weight; bias correction | SGD vs momentum vs Adam curves on MNIST |
| 7 | Training deep nets | He/Xavier init, BatchNorm, LayerNorm, dropout | Vanishing and exploding gradients | Gradient norm per layer vs depth, with and without normalisation |
| 8 | Convolutions | Conv2d via im2col, max pooling | Why CNNs suit images; weight sharing | Small CNN vs MLP on MNIST or CIFAR-10 |
| 9 | Attention | Embedding, self-attention, a tiny Transformer | Queries, keys, values; why scale by the square root of d | Character-level text model trained on Shakespeare, with sample output |
| 10 | Research capstone | SAM optimiser; Hessian top eigenvalue via power iteration | Loss-landscape sharpness and generalisation | SGD vs SAM: accuracy and sharpness over 3 seeds |

Stages 0 to 2 are the most important. If those click, the rest builds on them naturally.

## What the finished repo shows

- A library you wrote and can explain line by line, tested against PyTorch.
- Ten experiments with real, logged numbers: the classic ML baseline, MNIST, the optimiser comparison, depth and normalisation, CNN vs MLP, the text model, and the SAM study.
- A README where every claim links to a saved result. No targets presented as achievements.

## Pace

About one stage per one to three sessions, depending on how deep you want to go. Stages 0 to 2 can be done in a week.

## Decision needed

Start with stage 0, or jump to stage 1 if the chain rule and NumPy already feel comfortable.
