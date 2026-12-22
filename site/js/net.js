/** A 3-4-4-1 network with tanh hidden layers, trained on one example. No drawing here. */
export const SIZES = [3, 4, 4, 1];
export const INPUT = [0.9, -0.5, 0.7];
export const TARGET = 1;
export const RATE = 0.02;

/** The same starting weights every time, between -0.8 and 0.8. */
export function create() {
  let state = 7;
  const next = () => ((state = (state * 16807) % 2147483647) / 2147483647) * 1.6 - 0.8;
  return SIZES.slice(1).map((n, l) => ({
    w: Array.from({ length: n }, () => Array.from({ length: SIZES[l] }, next)),
    b: Array(n).fill(0),
  }));
}

/** The value of every neuron, layer by layer. */
export function forward(net) {
  const values = [INPUT];
  net.forEach(({ w, b }, l) => {
    const sums = w.map((row, j) => row.reduce((s, v, i) => s + v * values[l][i], b[j]));
    values.push(l === net.length - 1 ? sums : sums.map(Math.tanh));
  });
  return values;
}
export const loss = (values) => (values.at(-1)[0] - TARGET) ** 2;

/** The gradient of the loss for every weight and bias. */
export function backward(net, values) {
  let delta = [2 * (values.at(-1)[0] - TARGET)];
  const grads = [];
  for (let l = net.length - 1; l >= 0; l--) {
    grads[l] = { w: delta.map((d) => values[l].map((v) => d * v)), b: delta };
    delta = values[l].map((v, i) => delta.reduce((s, d, j) => s + d * net[l].w[j][i], 0) * (1 - v * v));
  }
  return grads;
}

export function update(net, grads) {
  return net.map(({ w, b }, l) => ({
    w: w.map((row, j) => row.map((v, i) => v - RATE * grads[l].w[j][i])),
    b: b.map((v, j) => v - RATE * grads[l].b[j]),
  }));
}
