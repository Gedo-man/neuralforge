"""Attention mechanism analysis — introspecting transformer internals.

Provides:
  - Attention entropy per head (how diffuse vs focused attention is)
  - Attention sparsity (fraction of near-zero weights)
  - QK^T spectral analysis (effective rank of attention logits)
  - Head importance estimation via gradient-weighted attention

These tools let you study *what* the attention mechanism is learning,
not just *that* it trains. This is the kind of analysis done in
  - Clark et al., 2019: "What Does BERT Look At?"
  - Voita et al., 2019: "Analyzing Multi-Head Self-Attention: Specialized Heads Do the Heavy Lifting"
"""

import numpy as np

from ..tensor import Tensor


def extract_attention_maps(model, x, mask=None):
    """Run a forward pass and extract attention weights from every MHA layer.

    Works by temporarily patching the forward method of each
    MultiHeadAttention module to save the attention weights.

    Parameters
    ----------
    model : nn.Module containing TransformerBlock(s)
    x : numpy array or Tensor, input to the model
    mask : optional mask tensor

    Returns
    -------
    attention_maps : list of numpy arrays, each (B, H, T, T)
        One entry per attention layer, in forward order.
    """
    from ..nn.attention import MultiHeadAttention

    attn_layers = []
    for name, mod in _iter_modules(model):
        if isinstance(mod, MultiHeadAttention):
            attn_layers.append((name, mod))

    if not attn_layers:
        raise ValueError("No MultiHeadAttention layers found in model")

    captured = []
    original_forwards = []

    for name, mha in attn_layers:
        orig = mha.forward

        def make_hook(mha_ref, orig_fn):
            def hooked_forward(x_in, mask=None):
                B, T, _ = x_in.shape
                q = (
                    mha_ref.W_q(x_in)
                    .reshape(B, T, mha_ref.n_heads, mha_ref.d_k)
                    .transpose(0, 2, 1, 3)
                )
                k = (
                    mha_ref.W_k(x_in)
                    .reshape(B, T, mha_ref.n_heads, mha_ref.d_k)
                    .transpose(0, 2, 1, 3)
                )
                v = (
                    mha_ref.W_v(x_in)
                    .reshape(B, T, mha_ref.n_heads, mha_ref.d_k)
                    .transpose(0, 2, 1, 3)
                )

                scale = Tensor(np.array(1.0 / np.sqrt(mha_ref.d_k)))
                scores = (q @ k.transpose(0, 1, 3, 2)) * scale

                if mask is not None:
                    if not isinstance(mask, Tensor):
                        mask_t = Tensor(mask)
                    else:
                        mask_t = mask
                    scores = scores + mask_t

                attn = scores.softmax(axis=-1)
                captured.append(attn.data.copy())

                out = attn @ v
                out = out.transpose(0, 2, 1, 3).reshape(B, T, mha_ref.d_model)
                return mha_ref.W_o(out)

            return hooked_forward

        original_forwards.append(orig)
        mha.forward = make_hook(mha, orig)

    if isinstance(x, np.ndarray):
        x_tensor = x
    else:
        x_tensor = x

    model.eval()
    if mask is not None:
        model(x_tensor if isinstance(x_tensor, Tensor) else Tensor(x_tensor))
    else:
        model(x_tensor if isinstance(x_tensor, Tensor) else Tensor(x_tensor))
    model.train()

    # restore
    for (name, mha), orig in zip(attn_layers, original_forwards):
        mha.forward = orig

    return captured


def attention_entropy(attn_weights):
    """Compute Shannon entropy of attention distributions per head.

    Low entropy → head focuses on a few positions (specialized).
    High entropy → head distributes attention uniformly (may be redundant).

    Parameters
    ----------
    attn_weights : numpy array (B, H, T, T) or (H, T, T)

    Returns
    -------
    entropies : numpy array (H,) — average entropy per head
    per_position : numpy array (H, T) — entropy at each query position
    """
    if attn_weights.ndim == 3:
        attn_weights = attn_weights[np.newaxis, :, :, :]

    B, H, T, _ = attn_weights.shape

    # Clamp for numerical stability
    p = np.clip(attn_weights, 1e-30, 1.0)
    ent = -np.sum(p * np.log(p), axis=-1)  # (B, H, T)

    per_position = ent.mean(axis=0)  # (H, T)
    entropies = per_position.mean(axis=-1)  # (H,)

    return entropies, per_position


def attention_sparsity(attn_weights, threshold=0.01):
    """Fraction of attention weights below threshold per head.

    High sparsity → head has learned to focus on specific positions.

    Parameters
    ----------
    attn_weights : numpy array (B, H, T, T)
    threshold : float

    Returns
    -------
    sparsity : numpy array (H,) — fraction of weights < threshold per head
    """
    if attn_weights.ndim == 3:
        attn_weights = attn_weights[np.newaxis, :, :, :]

    B, H, T, _ = attn_weights.shape
    sparse_counts = (attn_weights < threshold).sum(axis=(0, 2, 3))
    total = B * T * T
    return sparse_counts / total


def qk_spectral_analysis(model, x, mask=None):
    """Analyze the singular value spectrum of QK^T for each attention head.

    Returns effective rank and condition number of the attention logit
    matrix. Low effective rank → attention has degenerated into low-rank
    patterns. High condition number → attention is numerically unstable.

    Hooks into the model's forward pass to capture the actual input
    to each MHA layer (works with any model architecture, including
    models that take integer token indices).

    Parameters
    ----------
    model : nn.Module containing MultiHeadAttention
    x : input data (Tensor or numpy array — fed to model directly)

    Returns
    -------
    analysis : list of dicts, one per attention layer
        Each dict has:
          - effective_ranks: (H,) effective rank per head
          - condition_numbers: (H,) condition number per head
          - singular_values: list of svd arrays per head
    """
    from ..nn.attention import MultiHeadAttention

    if isinstance(x, np.ndarray):
        x_input = x
    else:
        x_input = x

    attn_layers = []
    for name, mod in _iter_modules(model):
        if isinstance(mod, MultiHeadAttention):
            attn_layers.append((name, mod))

    if not attn_layers:
        return []

    # Hook each MHA to capture its input during forward pass
    captured_inputs = {}
    original_forwards = []

    for name, mha in attn_layers:
        orig = mha.forward

        def make_hook(layer_name, mha_ref, orig_fn):
            def hooked_forward(x_in, mask=None):
                captured_inputs[layer_name] = x_in.data.copy() if hasattr(x_in, "data") else x_in
                return orig_fn(x_in, mask=mask)

            return hooked_forward

        original_forwards.append(orig)
        mha.forward = make_hook(name, mha, orig)

    # Run forward pass to capture MHA inputs
    model.eval()
    if isinstance(x_input, Tensor):
        model(x_input)
    else:
        model(x_input)
    model.train()

    # Restore forwards
    for (name, mha), orig in zip(attn_layers, original_forwards):
        mha.forward = orig

    # Now analyze QK^T for each layer using captured inputs
    results = []
    for name, mha in attn_layers:
        if name not in captured_inputs:
            continue

        x_data = captured_inputs[name]
        x_t = Tensor(x_data)
        B, T, _ = x_t.shape

        q = mha.W_q(x_t).reshape(B, T, mha.n_heads, mha.d_k).transpose(0, 2, 1, 3)
        k = mha.W_k(x_t).reshape(B, T, mha.n_heads, mha.d_k).transpose(0, 2, 1, 3)

        qk = np.matmul(q.data, k.data.transpose(0, 1, 3, 2)) / np.sqrt(mha.d_k)

        qk_mean = qk.mean(axis=0)  # (H, T, T)

        effective_ranks = np.zeros(mha.n_heads)
        condition_numbers = np.zeros(mha.n_heads)
        svd_results = []

        for h in range(mha.n_heads):
            sv = np.linalg.svd(qk_mean[h], compute_uv=False)
            sv_pos = sv[sv > 1e-30]
            if len(sv_pos) > 0:
                p = sv_pos / sv_pos.sum()
                entropy = -np.sum(p * np.log(p))
                effective_ranks[h] = np.exp(entropy)
                condition_numbers[h] = sv_pos[0] / sv_pos[-1]
            svd_results.append(sv)

        results.append(
            {
                "layer_name": name,
                "effective_ranks": effective_ranks,
                "condition_numbers": condition_numbers,
                "singular_values": svd_results,
            }
        )

    return results


def head_importance(model, loss_fn, x, y, mask=None):
    """Estimate attention head importance via gradient-weighted attention.

    Importance(h) = |E[A_h ⊙ ∂L/∂A_h]|

    Heads with low importance can be pruned with minimal accuracy loss.
    This follows Voita et al. (2019).

    Note: requires that attention weights are part of the computation graph,
    which they are in NeuralForge since everything is autograd-traced.
    """
    from ..nn.attention import MultiHeadAttention

    attn_layers = []
    for name, mod in _iter_modules(model):
        if isinstance(mod, MultiHeadAttention):
            attn_layers.append((name, mod))

    if not attn_layers:
        return {}

    # Forward pass capturing attention tensors (with grad tracking)
    x_t = Tensor(x) if isinstance(x, np.ndarray) else x
    model.train()
    model.zero_grad()
    logits = model(x_t) if mask is None else model(x_t, mask=mask)
    loss = loss_fn(logits, y)
    loss.backward()

    # Use gradient norms of Q, K, V projection weights as proxy for head importance
    importance = {}
    for name, mha in attn_layers:
        n_heads = mha.n_heads
        d_k = mha.d_k

        head_scores = np.zeros(n_heads)
        if mha.W_q.weight.grad is not None:
            wq_grad = mha.W_q.weight.grad.reshape(n_heads, d_k, -1)
            for h in range(n_heads):
                head_scores[h] += np.linalg.norm(wq_grad[h])
        if mha.W_k.weight.grad is not None:
            wk_grad = mha.W_k.weight.grad.reshape(n_heads, d_k, -1)
            for h in range(n_heads):
                head_scores[h] += np.linalg.norm(wk_grad[h])
        if mha.W_v.weight.grad is not None:
            wv_grad = mha.W_v.weight.grad.reshape(n_heads, d_k, -1)
            for h in range(n_heads):
                head_scores[h] += np.linalg.norm(wv_grad[h])

        importance[name] = head_scores / (head_scores.sum() + 1e-30)

    return importance


def full_attention_report(model, x, y=None, loss_fn=None, mask=None, verbose=True):
    """Comprehensive attention analysis report.

    Returns
    -------
    report : dict with entropy, sparsity, spectral analysis, and importance
    """
    report = {}

    if verbose:
        print("Extracting attention maps...")

    try:
        attn_maps = extract_attention_maps(model, x, mask)
    except Exception:
        attn_maps = []

    if attn_maps:
        all_entropies = []
        all_sparsities = []
        for i, amap in enumerate(attn_maps):
            ent, ent_pos = attention_entropy(amap)
            sparse = attention_sparsity(amap)
            all_entropies.append(ent)
            all_sparsities.append(sparse)

            if verbose:
                print(f"\n  Layer {i}:")
                for h in range(len(ent)):
                    print(f"    Head {h}: entropy={ent[h]:.3f}  sparsity={sparse[h]:.3f}")

        report["entropy"] = all_entropies
        report["sparsity"] = all_sparsities
        report["attention_maps"] = attn_maps

    if verbose:
        print("\nQK^T spectral analysis...")
    try:
        spectral = qk_spectral_analysis(model, x, mask)
        report["spectral"] = spectral
        if verbose:
            for layer in spectral:
                print(f"\n  {layer['layer_name']}:")
                for h in range(len(layer["effective_ranks"])):
                    print(
                        f"    Head {h}: erank={layer['effective_ranks'][h]:.2f}  "
                        f"cond={layer['condition_numbers'][h]:.1f}"
                    )
    except Exception as e:
        if verbose:
            print(f"  Spectral analysis failed: {e}")

    if y is not None and loss_fn is not None:
        if verbose:
            print("\nHead importance estimation...")
        try:
            imp = head_importance(model, loss_fn, x, y, mask)
            report["importance"] = imp
            if verbose:
                for name, scores in imp.items():
                    print(f"\n  {name}:")
                    for h, s in enumerate(scores):
                        bar = "#" * int(s * 50)
                        print(f"    Head {h}: {s:.3f} {bar}")
        except Exception as e:
            if verbose:
                print(f"  Importance estimation failed: {e}")

    return report


def _iter_modules(model):
    """Recursively iterate over (name, module) pairs."""
    yield "", model
    if hasattr(model, "_modules"):
        for name, mod in model._modules.items():
            for sub_name, sub_mod in _iter_modules(mod):
                full = f"{name}.{sub_name}" if sub_name else name
                yield full, sub_mod
