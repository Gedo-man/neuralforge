/**
 * A tiny JavaScript version of the idea in neuralforge/tensor.py, small enough to trace.
 * It drives the diagrams, so every number on the page is computed, not typed in.
 */
class Node {
  constructor(name, value, parents = [], rule = "input") {
    Object.assign(this, { name, value, parents, rule });
  }

  /** What this node sends back to each input when its gradient is g. */
  sendBack(g) {
    const [p, q] = this.parents;
    if (this.rule === "mul") return [{ to: p, amount: g * q.value }, { to: q, amount: g * p.value }];
    if (this.rule === "add") return [{ to: p, amount: g }, { to: q, amount: g }];
    return [];
  }
}

/** The worked example from docs/BACKWARD.md: a = x * x, b = a + x, y = a * b. */
export function exampleGraph(xValue) {
  const x = new Node("x", xValue);
  const a = new Node("a", x.value * x.value, [x, x], "mul");
  const b = new Node("b", a.value + x.value, [a, x], "add");
  const y = new Node("y", a.value * b.value, [a, b], "mul");
  return { x, a, b, y };
}

/** Lists every node after its inputs, with the same loop as Tensor.backward, and records each move. */
export function sortGraph(root) {
  const list = [];
  const seen = new Set([root]);
  const stack = [{ node: root, next: 0 }];
  const moves = [];
  const record = (kind, node) => moves.push({ kind, node: node.name, stack: stack.map((s) => s.node.name), list: list.map((n) => n.name) });
  record("start", root);
  while (stack.length) {
    const top = stack[stack.length - 1];
    let opened = null;
    while (top.next < top.node.parents.length && !opened) {
      const parent = top.node.parents[top.next++];
      if (!seen.has(parent)) opened = parent;
    }
    if (opened) {
      seen.add(opened);
      stack.push({ node: opened, next: 0 });
      record("open", opened);
    } else {
      list.push(top.node);
      stack.pop();
      record("list", top.node);
    }
  }
  return { list, moves };
}

/** Runs the backward pass over `order` and returns one record per node. */
export function runBackward(order, root) {
  const grads = new Map(order.map((n) => [n, 0]));
  grads.set(root, 1);
  const snapshot = () => Object.fromEntries([...grads].map(([n, g]) => [n.name, g]));
  return order.map((node) => {
    const g = grads.get(node);
    const sent = node.sendBack(g);
    for (const { to, amount } of sent) grads.set(to, grads.get(to) + amount);
    return { node: node.name, rule: node.rule, grad: g, sent: sent.map((s) => ({ to: s.to.name, amount: s.amount })), grads: snapshot() };
  });
}

export const format = (n) => {
  const r = Math.round(n * 1000) / 1000;
  return (Object.is(r, -0) ? 0 : r).toLocaleString("en-US", { maximumFractionDigits: 3 }).replace("-", "−");
};
