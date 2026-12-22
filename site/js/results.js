/** Test accuracy per optimizer, from results/mnist_runs.csv. */
import { ci95, csv, figure, mean, percent, rowChart } from "../charts.js";

const NAMES = { sgd: "SGD", momentum: "Momentum", adam: "Adam", adamw: "AdamW", sam: "SAM" };
figure("fig-optimizers", async (el) => {
  const runs = await csv("data/mnist_runs.csv");
  const rows = Object.entries(NAMES).map(([key, name]) => {
    const values = runs.filter((r) => r.optimizer === key).map((r) => r.test_accuracy);
    const [m, half] = [mean(values), ci95(values)];
    return { name, color: "var(--ink)", values, mean: m, lo: m - half, hi: m + half };
  });
  rowChart(el, { rows, xLabel: "Test accuracy", format: percent(2) });
});
