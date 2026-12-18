# Status of the notes in this folder

Date: 2026-09-29

The code lives in `AIModelCore__Autograd-Transformer-Optimization`. Read that README and the tests before these notes.

`HOW_TO_UNDERSTAND.md`, `PROJECT_ANALYSIS.md`, `QUICK_REFERENCE.md`, `README_ANALYSIS.md`, and `DEEP_DIVE_ADVANCED.md` were written as a study guide. They overstate the repository. In particular:

- MNIST 97% and CIFAR-10 85% are targets in the example scripts, not logged accuracies.
- Library-wide PyTorch parity at 1e-15 is not what `tests/test_parity.py` covers.
- Scores such as 10/10 and “published results” are not measurements.

Do not copy those sentences onto a resume or into the portfolio site.
