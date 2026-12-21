/** Charts of the MNIST runs, used by the overview, MNIST and sharpness pages. */
import { ci95, csv, figure, fixed, lineChart, mean, percent, rowChart } from "./charts.js";

const NAMES = [["sgd", "SGD", "var(--s1)"], ["momentum", "SGD + momentum", "var(--s2)"], ["adam", "Adam", "var(--s3)"], ["adamw", "AdamW", "var(--s4)"], ["sam", "SAM", "var(--s5)"]];
const rowsFor = (runs, key) =>
  NAMES.map(([id, name, color]) => {
    const values = runs.filter((r) => r.optimizer === id).map((r) => r[key]);
    const m = mean(values);
    return { name, color, values, mean: m, lo: m - ci95(values), hi: m + ci95(values) };
  });
const has = (id) => document.getElementById(id);

if (has("accuracy")) figure("accuracy", async (el) => rowChart(el, { rows: rowsFor(await csv("data/mnist_runs.csv"), "test_accuracy"), format: percent(2), xLabel: "Test accuracy" }));
if (has("curvature")) figure("curvature", async (el) => rowChart(el, { rows: rowsFor(await csv("data/mnist_runs.csv"), "top_eigenvalue"), format: fixed(1), xLabel: "Largest Hessian eigenvalue" }));
if (has("curves")) {
  const SHOW = {
    val_accuracy: { yLabel: "Validation accuracy", format: percent(1) },
    train_loss: { yLabel: "Training loss, averaged over the epoch", format: fixed(3) },
    val_loss: { yLabel: "Validation loss", format: fixed(3) },
  };
  figure("curves", async (el) => {
    const log = await csv("data/mnist_epochs.csv");
    const draw = () => {
      const key = has("curve-pick").value;
      lineChart(el, {
        xLabel: "Epoch",
        ...SHOW[key],
        series: NAMES.map(([id, name, color]) => ({
          name,
          color,
          points: Array.from({ length: 10 }, (_, i) => {
            const v = log.filter((r) => r.optimizer === id && r.epoch === i + 1).map((r) => r[key]);
            return { x: i + 1, y: mean(v), lo: Math.min(...v), hi: Math.max(...v) };
          }),
        })),
      });
    };
    has("curve-pick").addEventListener("change", draw);
    draw();
  });
}
