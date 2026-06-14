"""GPU training backend for the Coalesced Tsetlin Machine.

The Tsetlin Machine forward pass and the Type I and Type II feedback are both
batched Boolean operations, so they map cleanly onto a GPU. This module trains
the same automaton state and clause weights as the numba CPU kernel, but with
torch tensor operations on the device, which is roughly an order of magnitude
faster on a many-class problem and avoids CPU contention entirely.

The feedback is batch accumulated: clause outputs and class scores are computed
at the minibatch-start state, then per (sample, clause, literal) Type I and Type
II updates are reduced over the batch into an integer automaton-state delta and
applied once. This is the standard GPU Tsetlin Machine relaxation of the strictly
online update, and it matches the numba kernel up to within-minibatch staleness.
The semantics (an empty clause fires during training; the sign of a clause
weight is its polarity; the hardest competitor is the negative class) are
identical to :mod:`cdllm.tm.coalesced`.
"""

from __future__ import annotations

import numpy as np


def cuda_available() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:  # pragma: no cover
        return False


def train(
    ta: np.ndarray,
    weight: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    *,
    n_states: int,
    T: int,
    s: float,
    epochs: int,
    batch_size: int,
    seed: int,
    neg_sampling: str = "hardest",
    device: str = "cuda",
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    eval_every: int = 1,
    predict_fn=None,
):
    """Train ``ta`` and ``weight`` in place-equivalent fashion on the GPU.

    Returns ``(ta, weight, history, best_val_acc)`` with numpy arrays. The host
    arrays are not mutated; the trained state is returned.
    """
    import torch

    torch.manual_seed(seed)
    dev = torch.device(device)
    f = X.shape[1]
    m = 2 * f
    n_clauses = ta.shape[0]
    n_classes = weight.shape[1]
    n = X.shape[0]
    two_state = 2 * n_states
    s_rew = (s - 1.0) / s
    s_inv = 1.0 / s

    ta_t = torch.as_tensor(ta, dtype=torch.int32, device=dev)
    w_t = torch.as_tensor(weight, dtype=torch.int32, device=dev)
    X_t = torch.as_tensor(X, dtype=torch.float32, device=dev)  # [n, f]
    y_t = torch.as_tensor(np.asarray(y), dtype=torch.long, device=dev)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    def literals(Xb):  # [b, m] float (positive bank then negated bank)
        return torch.cat([Xb, 1.0 - Xb], dim=1)

    def clause_outputs(L, train_rule):
        # incl: [N, m]; notfire[b, j] = sum_k incl[j,k] * (1 - L[b,k])
        incl = (ta_t > n_states).float()
        notfire = (1.0 - L) @ incl.T  # [b, N]
        co = notfire == 0.0
        if not train_rule:
            co = co & (incl.sum(1) > 0).unsqueeze(0)
        return co  # [b, N] bool

    history: list[dict] = []
    best_acc = -1.0
    best_ta = ta_t.clone()
    best_w = w_t.clone()

    idx_all = torch.arange(n, device=dev)
    for epoch in range(epochs):
        perm = torch.randperm(n, generator=gen, device=dev)
        for start in range(0, n, batch_size):
            bidx = perm[start : start + batch_size]
            Xb = X_t[bidx]
            yb = y_t[bidx]
            b = Xb.shape[0]
            L = literals(Xb)  # [b, m]
            co = clause_outputs(L, train_rule=True)  # [b, N]
            cof = co.float()
            S = cof @ w_t.float()  # [b, C]

            # Negative class.
            if neg_sampling == "hardest" and n_classes > 1:
                masked = S.clone()
                masked[torch.arange(b, device=dev), yb] = -1e30
                yn = masked.argmax(1)
            else:
                yn = torch.randint(0, n_classes, (b,), generator=gen, device=dev)
                clash = yn == yb
                while clash.any():
                    yn[clash] = torch.randint(0, n_classes, (int(clash.sum()),), generator=gen, device=dev)
                    clash = yn == yb

            Sv_pos = S.gather(1, yb.view(-1, 1)).squeeze(1).clamp(-T, T)
            Sv_neg = S.gather(1, yn.view(-1, 1)).squeeze(1).clamp(-T, T)
            p_pos = (T - Sv_pos) / (2.0 * T)  # [b]
            p_neg = (T + Sv_neg) / (2.0 * T)

            Wt = w_t[:, yb].T  # [b, N] weight of each clause for the sample target
            Wn = w_t[:, yn].T
            sel_pos = torch.rand((b, n_clauses), generator=gen, device=dev) <= p_pos.unsqueeze(1)
            sel_neg = torch.rand((b, n_clauses), generator=gen, device=dev) <= p_neg.unsqueeze(1)

            # Feedback gates per (sample, clause).
            g1 = ((sel_pos & (Wt >= 0)) | (sel_neg & (Wn < 0))) & co  # Type I, clause fired
            g1nf = ((sel_pos & (Wt >= 0)) | (sel_neg & (Wn < 0))) & (~co)  # Type I, not fired
            g2 = ((sel_pos & (Wt < 0)) | (sel_neg & (Wn > 0))) & co  # Type II, clause fired

            # Weight updates: +1 to target, -1 to neg, whenever selected and fired.
            inc_t = (sel_pos & co).float()  # [b, N]
            inc_n = (sel_neg & co).float()
            yb_oh = torch.zeros((b, n_classes), device=dev)
            yb_oh.scatter_(1, yb.view(-1, 1), 1.0)
            yn_oh = torch.zeros((b, n_classes), device=dev)
            yn_oh.scatter_(1, yn.view(-1, 1), 1.0)
            dW = (inc_t.T @ yb_oh) - (inc_n.T @ yn_oh)  # [N, C]
            w_t += dW.to(torch.int32)

            # Automaton-state delta. The number of samples that trigger a given
            # per-literal update is a matmul; the sum of that many Bernoulli draws
            # is one Binomial draw, so the whole stochastic update reduces to three
            # [N, m] Binomial samples (distributionally identical to per-sample
            # draws, but with no [batch, N, m] tensor).
            excluded = (ta_t <= n_states).float()  # [N, m]
            g1f = g1.float()  # [b, N]
            g2f = g2.float()
            notL = 1.0 - L  # [b, m]
            cnt_inc = g1f.T @ L  # [N, m] samples with Type I and literal==1
            cnt_dec = g1f.T @ notL + g1nf.float().sum(0).unsqueeze(1)  # Type I dec (lit==0, plus all for non-fired)
            cnt_t2 = g2f.T @ notL  # [N, m] samples with Type II and literal==0
            inc = torch.binomial(cnt_inc, torch.full_like(cnt_inc, s_rew))
            dec = torch.binomial(cnt_dec, torch.full_like(cnt_dec, s_inv))
            t2 = cnt_t2 * excluded  # Type II includes with probability 1, only if excluded
            ta_t += (inc - dec + t2).to(torch.int32)
            ta_t.clamp_(1, two_state)

        if X_val is not None and y_val is not None and (epoch % eval_every == 0 or epoch == epochs - 1):
            acc = _val_acc_gpu(ta_t, w_t, X_val, n_states, y_val, dev)
            history.append({"epoch": epoch, "val_acc": acc})
            if acc > best_acc:
                best_acc = acc
                best_ta = ta_t.clone()
                best_w = w_t.clone()

    if best_acc >= 0:
        ta_out, w_out = best_ta, best_w
    else:
        ta_out, w_out = ta_t, w_t
    return ta_out.cpu().numpy(), w_out.cpu().numpy(), history, (best_acc if best_acc >= 0 else float("nan"))


def _val_acc_gpu(ta_t, w_t, X_val, n_states, y_val, dev):
    import torch

    Xv = torch.as_tensor(X_val, dtype=torch.float32, device=dev)
    incl = (ta_t > n_states).float()
    has = (incl.sum(1) > 0).unsqueeze(0)
    out = []
    bs = 4096
    for i in range(0, Xv.shape[0], bs):
        Xb = Xv[i : i + bs]
        L = torch.cat([Xb, 1.0 - Xb], dim=1)
        notfire = (1.0 - L) @ incl.T
        co = (notfire == 0.0) & has
        S = co.float() @ w_t.float()
        out.append(S.argmax(1))
    pred = torch.cat(out).cpu().numpy()
    return float((pred == np.asarray(y_val)).mean())
