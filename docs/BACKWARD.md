# `backward()`, explained slowly

What `loss.backward()` does, worked through by hand on one small example, and why this library's version uses a loop instead of recursion.

Code: `Tensor.backward` in `neuralforge/tensor.py`. Tests: `tests/test_backward.py`.

## 1. The question it answers

Training asks one question about every weight: *if I nudge this number up a little, does the loss go up or down, and how fast?* That rate is the **gradient**. A gradient of 5 means "increase me by 0.001 and the loss rises by about 0.005", so training moves the weight the other way.

`backward()` answers that question for every weight in one pass.

## 2. One worked example

```python
x = Tensor(np.array([3.0]), requires_grad=True)
a = x * x      # 9
b = a + x      # 12
y = a * b      # 108
```

As the code runs, each result remembers which tensors it was made from (`_parents`). That record is the **computation graph**:

```mermaid
graph LR
  x["x = 3"] --> a["a = x * x = 9"]
  x --> b["b = a + x = 12"]
  a --> b
  a --> y["y = a * b = 108"]
  b --> y
```

### The local rules

Each operation knows only how its own output reacts to its own inputs:

| Operation | If the output's gradient is `g`, send back |
| --- | --- |
| `out = p + q` | `g` to `p`, `g` to `q` |
| `out = p * q` | `g * q` to `p`, `g * p` to `q` |

The **chain rule** says you may multiply these local effects along a path, and add them up when there are several paths.

### Going backwards

Start at the end with `y.grad = 1` (y changes one-for-one with itself).

| Step | Node | Its gradient | What it sends back | Running totals |
| --- | --- | --- | --- | --- |
| 1 | `y = a * b` | 1 | `1 * b = 12` to a, `1 * a = 9` to b | a = 12, b = 9 |
| 2 | `b = a + x` | 9 | 9 to a, 9 to x | a = 12 + 9 = 21, x = 9 |
| 3 | `a = x * x` | 21 | `21 * 3 = 63` to x, twice | x = 9 + 63 + 63 = 135 |

So `x.grad = 135`. Check with ordinary calculus: `y = x^4 + x^3`, so `dy/dx = 4x^3 + 3x^2 = 108 + 27 = 135`.

Two things to notice:

- Gradients are **added**, not overwritten. `x` affects `y` through several paths and every path counts.
- Step 3 had to wait for step 2. If `a` had run while its total was still 12, `x` would have ended with a wrong answer.

## 3. Why the order matters

The rule is: **a node may run only after everything that used it has run.**

To get such an order, list the nodes so that each one comes after its inputs, then read the list in reverse. This is a **topological sort**. Here the list is `x, a, b, y`, and reversed it is `y, b, a, x`, the order used in the table above.

To build the list, start at `y` and follow this instruction for each node: *deal with all my inputs first, then add me to the list.* Skip nodes already seen.

## 4. What was wrong with recursion

The old code expressed that instruction as a function that called itself:

```python
def _build_topo(tensor):
    if id(tensor) not in visited:
        visited.add(id(tensor))
        for parent in tensor._parents:
            _build_topo(parent)      # pause here, go deal with the parent
        topo.append(tensor)
```

This is correct, but each paused call stays open until its inputs are finished. A chain of 5,000 operations needs 5,000 open calls. Python stops at about 1,000 by default and raises `RecursionError`. Deep networks and long sequences can build graphs that deep.

## 5. The version used now

The new code does the same walk, but keeps its own list of paused nodes:

```python
topo = []
visited = {id(self)}
stack = [(self, iter(self._parents))]        # (node, inputs not looked at yet)
while stack:
    tensor, parents = stack[-1]              # the node being worked on
    for parent in parents:
        if id(parent) not in visited:
            visited.add(id(parent))
            stack.append((parent, iter(parent._parents)))
            break                            # deal with this input first
    else:                                    # no unseen inputs left
        topo.append(tensor)
        stack.pop()
```

- `stack` replaces Python's open calls. It is an ordinary list, so its size is limited by memory.
- `iter(...)` is a bookmark. When the loop returns to a node, it carries on from the next input instead of starting again.
- `for ... else`: the `else` part runs only if the loop finished without `break`, meaning every input has been dealt with.

Tracing the example (each stack is written bottom to top):

| Stack | What happens | List so far |
| --- | --- | --- |
| y | y's first input, a, is new | |
| y, a | a's input, x, is new | |
| y, a, x | x has no inputs, so it is listed | x |
| y, a | both inputs of a are seen, so a is listed | x, a |
| y | y's next input, b, is new | x, a |
| y, b | both inputs of b are seen, so b is listed | x, a, b |
| y | nothing left, so y is listed | x, a, b, y |

The gradients are the same as before. Only the depth limit is gone.

## 6. How it is tested

- A chain five times deeper than Python's recursion limit. The old code fails this test; the new code passes.
- The worked example above, expecting 135.
- `x * x`, where the same input is used twice.

## 7. Check yourself

1. In step 2, why does `b = a + x` send the same number to both inputs?
2. What would `x.grad` be if gradients were overwritten instead of added?
3. Change the example to `b = a * x`. Work out `x.grad` by hand, then run it.

<details>
<summary>Answers</summary>

1. Raising either input of a sum by some amount raises the output by exactly that amount.
2. 27. `a` would keep only the last value sent to it, 9, instead of 21. It would then send `9 * 3 = 27` to `x` twice, and `x` would keep only one of them.
3. `y = x^2 * x^3 = x^5`, so `dy/dx = 5x^4 = 405`.

</details>
