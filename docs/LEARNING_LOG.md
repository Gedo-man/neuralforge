# Learning log

One entry per concept or change, newest first.

## 2026-12-20: `backward()` without recursion

- **What changed:** `Tensor.backward()` orders the graph with a loop and an explicit stack instead of a function that calls itself.
- **Why:** the old version stopped with `RecursionError` on graphs deeper than about 1,000 operations.
- **Evidence:** `tests/test_backward.py`. The deep-graph test fails on the old code and passes on the new.
- **Explanation:** [BACKWARD.md](BACKWARD.md)
- **In my own words:** _to be written after reading the explanation_
