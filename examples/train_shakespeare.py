#!/usr/bin/env python3
"""Train a decoder-only Transformer (mini-GPT) on Tiny Shakespeare.

Architecture : Embedding + 4 TransformerBlocks + LayerNorm + Linear head
Config       : d_model=128, n_heads=4, context_length=256
Optimizer    : AdamW  lr=3e-4
Target       : loss < 1.5, generated text is recognisably English
"""

import sys, os, time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from neuralforge.tensor import Tensor
from neuralforge.nn import (
    Module, Embedding, Linear, LayerNorm, TransformerBlock,
    CrossEntropyLoss,
)
from neuralforge.optim import AdamW
from neuralforge.optim.scheduler import WarmupCosineScheduler
from neuralforge.data import load_shakespeare


# ---- model ----

class MiniGPT(Module):
    """Tiny decoder-only Transformer language model."""

    def __init__(self, vocab_size, d_model=128, n_heads=4, n_layers=4,
                 ctx_len=256, dropout=0.1):
        super().__init__()
        self.ctx_len = ctx_len
        self.tok_emb = Embedding(vocab_size, d_model)
        self.pos_emb = Embedding(ctx_len, d_model)
        self.blocks = [TransformerBlock(d_model, n_heads, dropout=dropout)
                       for _ in range(n_layers)]
        for i, blk in enumerate(self.blocks):
            setattr(self, f"block_{i}", blk)
        self.ln_f = LayerNorm(d_model)
        self.head = Linear(d_model, vocab_size)

    def forward(self, idx):
        """
        Parameters
        ----------
        idx : ndarray of int, shape (B, T)
        """
        B, T = idx.shape
        tok = self.tok_emb(idx)                          # (B, T, d)
        pos = self.pos_emb(np.arange(T))                 # (T, d)
        x = tok + pos                                    # broadcast (B, T, d)

        causal_mask = np.triu(np.ones((T, T)), k=1) * (-1e9)
        causal_mask = Tensor(causal_mask)                # (T, T)

        for blk in self.blocks:
            x = blk(x, mask=causal_mask)

        x = self.ln_f(x)
        return self.head(x)                              # (B, T, vocab)


# ---- helpers ----

def encode(text, stoi):
    return np.array([stoi[c] for c in text], dtype=np.int64)


def decode(ids, itos):
    return "".join(itos[i] for i in ids)


def get_batch(data, batch_size, ctx_len):
    starts = np.random.randint(0, len(data) - ctx_len, size=batch_size)
    x = np.stack([data[s:s + ctx_len] for s in starts])
    y = np.stack([data[s + 1:s + ctx_len + 1] for s in starts])
    return x, y


def _generate(model, start_ids, max_new, ctx_len, temperature=0.8):
    model.eval()
    ids = list(start_ids)
    for _ in range(max_new):
        ctx = np.array(ids[-ctx_len:])[np.newaxis, :]
        logits = model(ctx)
        logits_np = logits.data[0, -1, :] / temperature
        probs = np.exp(logits_np - logits_np.max())
        probs /= probs.sum()
        nxt = np.random.choice(len(probs), p=probs)
        ids.append(int(nxt))
    model.train()
    return ids


# ---- main ----

def main():
    np.random.seed(42)

    # ---- data ----
    print("Loading Tiny Shakespeare ...")
    text = load_shakespeare()
    chars = sorted(set(text))
    vocab_size = len(chars)
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for c, i in stoi.items()}
    data = encode(text, stoi)
    print(f"  {len(text):,} characters, {vocab_size} unique tokens")

    split = int(0.9 * len(data))
    train_data, val_data = data[:split], data[split:]

    # ---- model ----
    ctx_len = 256
    model = MiniGPT(vocab_size, d_model=128, n_heads=4, n_layers=4,
                    ctx_len=ctx_len, dropout=0.1)
    print(f"Parameters: {model.num_parameters():,}")

    criterion = CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)

    batch_size = 32
    max_iters = 5000
    eval_interval = 250
    scheduler = WarmupCosineScheduler(optimizer, warmup_steps=200,
                                      total_steps=max_iters, eta_min=1e-5)

    print(f"\nTraining for {max_iters} iterations ...\n")

    for step in range(1, max_iters + 1):
        t0 = time.time()
        xb, yb = get_batch(train_data, batch_size, ctx_len)
        logits = model(xb)                                 # (B, T, vocab)
        B, T, V = logits.shape

        logits_flat = logits.reshape(B * T, V)
        targets_flat = yb.reshape(-1)
        loss = criterion(logits_flat, targets_flat)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        dt = time.time() - t0

        if step % eval_interval == 0 or step == 1:
            # validation loss
            vx, vy = get_batch(val_data, batch_size, ctx_len)
            model.eval()
            vlogits = model(vx)
            vloss = criterion(vlogits.reshape(B * T, V), vy.reshape(-1))
            model.train()
            print(f"step {step:5d}  train_loss={loss.item():.4f}  "
                  f"val_loss={vloss.item():.4f}  lr={optimizer.lr:.6f}  "
                  f"dt={dt:.2f}s")

    # ---- generate sample ----
    print("\n--- Generated text ---\n")
    seed = encode("\nTo be, or not to be", stoi)
    gen_ids = _generate(model, seed, max_new=500, ctx_len=ctx_len)
    print(decode(gen_ids, itos))


if __name__ == "__main__":
    main()
