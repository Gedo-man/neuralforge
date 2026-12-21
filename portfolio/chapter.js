// © 2026 Akhil Mavallapalli. All rights reserved: personal content.
/** This chapter's text and settings. The fields are explained in PortfolioWebsite/templates/chapter/chapter.js. */
export default {
  order: 80,
  pill: "NeuralForge",
  title: "How a neural network learns, built from scratch",
  body: "A small deep-learning library in Python and NumPy. It does what loss.backward() does in PyTorch, with every gradient worked out by hand, so each step can be read and checked.",
  hire: "Hand-written gradients, checked against numerical estimates and, for linear layers and cross-entropy, against PyTorch.",
  skills: ["Python", "NumPy", "Automatic differentiation", "Testing"],
  links: [
    { href: "./", label: "How backward() works" },
    { href: "https://github.com/ak-kalashnikov/neuralforge", label: "Code" },
  ],
  pages: [
    { title: "How it works", body: "Each result remembers which numbers it was made from. backward() walks that record in reverse and applies the chain rule at every step." },
    { title: "How it is checked", body: "Gradients are compared with finite-difference estimates. Linear layers and cross-entropy are also compared with PyTorch." },
    { title: "Where it stands", body: "Being rebuilt as a learning project. The core works and is tested. No training result has been logged yet." },
  ],
  form: "grad",
  color: 0x39abc7,
  island: { radius: 19, front: 11 },
  classic: { order: 80, date: "2026", featured: false },
  topic: "automatic differentiation",
  teaser: "The engine behind neural-network training, built by hand",
};
