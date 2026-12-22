"""ts2vec.py - TS2Vec (Yue et al. 2022) on KITTI OXTS vehicle signals, first-pass check (S).

    python p1/ts2vec.py
Signals: 15 OXTS channels (velocities, accelerations, angular rates), standardised; train sequences 0000-0015,
test 0016-0020. Encoder: input projection + 10 dilated residual conv blocks (128-d per time step), trained with the
hierarchical instance + temporal contrastive loss on two overlapping random crops with timestamp masking.
Probe: ridge regression from the representation at time t (max-pooled over the last 50 steps) to the mean forward
speed over the next 10 steps; test MSE. Reference: the same encoder randomly initialised.
Pass: loss decreased and probe MSE below the reference.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Run, device, loss_decreased, seed_all  # noqa: E402
from slam import KT  # noqa: E402

COLS = slice(8, 23)                              # vf vl vu ax ay az af al au wx wy wz wf wl wu


def load():
    seqs = {s: np.loadtxt(KT / "oxts" / f"{s:04d}.txt")[:, COLS].astype(np.float32) for s in range(21)}
    allv = np.concatenate([seqs[s] for s in range(16)])
    mu, sd = allv.mean(0), allv.std(0) + 1e-6
    return {s: (v - mu) / sd for s, v in seqs.items()}, mu, sd


class Block(nn.Module):
    def __init__(self, c, d):
        super().__init__()
        self.c1 = nn.Conv1d(c, c, 3, padding=d, dilation=d)
        self.c2 = nn.Conv1d(c, c, 3, padding=d, dilation=d)

    def forward(self, x):
        return x + self.c2(F.gelu(self.c1(F.gelu(x))))


class Enc(nn.Module):
    def __init__(self, cin=15, h=64, out=128, depth=10):
        super().__init__()
        self.inp = nn.Linear(cin, h)
        self.net = nn.Sequential(*[Block(h, 2 ** i) for i in range(depth)], nn.Conv1d(h, out, 1))

    def forward(self, x, mask=None):                                   # x: B T C -> B T D
        z = self.inp(x)
        if mask is not None:
            z = z * mask[..., None]
        return self.net(z.transpose(1, 2)).transpose(1, 2)


def inst_loss(a, b):                                                   # B T D each
    B = a.shape[0]
    if B == 1:
        return a.new_zeros(())
    z = torch.cat([a, b], 0).transpose(0, 1)                           # T 2B D
    sim = z @ z.transpose(1, 2)
    logits = torch.tril(sim, -1)[:, :, :-1] + torch.triu(sim, 1)[:, :, 1:]
    logits = -F.log_softmax(logits, -1)
    i = torch.arange(B, device=a.device)
    return (logits[:, i, B + i - 1].mean() + logits[:, B + i, i].mean()) / 2


def temp_loss(a, b):
    T = a.shape[1]
    if T == 1:
        return a.new_zeros(())
    z = torch.cat([a, b], 1)                                           # B 2T D
    sim = z @ z.transpose(1, 2)
    logits = torch.tril(sim, -1)[:, :, :-1] + torch.triu(sim, 1)[:, :, 1:]
    logits = -F.log_softmax(logits, -1)
    t = torch.arange(T, device=a.device)
    return (logits[:, t, T + t - 1].mean() + logits[:, T + t, t].mean()) / 2


def hier_loss(a, b):
    loss, d = 0.0, 0
    while a.shape[1] > 1:
        loss = loss + inst_loss(a, b) + temp_loss(a, b)
        d += 1
        a = F.max_pool1d(a.transpose(1, 2), 2).transpose(1, 2)
        b = F.max_pool1d(b.transpose(1, 2), 2).transpose(1, 2)
    loss = loss + inst_loss(a, b)
    return loss / (d + 1)


@torch.no_grad()
def probe_set(enc, seqs, ids, dev, vf_raw):
    X, Y = [], []
    for s in ids:
        v = torch.from_numpy(seqs[s])[None].to(dev)
        for t in range(50, len(seqs[s]) - 10, 3):
            win = enc(v[:, t - 50:t + 1])[0].max(0).values
            X.append(win.cpu().numpy())
            Y.append(vf_raw[s][t + 1:t + 11].mean())
    return np.array(X), np.array(Y)


def ridge(Xtr, Ytr, Xte, Yte):
    """Ridge probe; lambda in 1e-1 .. 1e4 picked on the last 20 % of the train windows (later sequences)."""
    m, s = Xtr.mean(0), np.maximum(Xtr.std(0), 1e-3)
    A, B = (Xtr - m) / s, np.clip((Xte - m) / s, -10, 10)
    k = int(len(A) * 0.8)

    def fit(A_, Y_, lam):
        return np.linalg.solve(A_.T @ A_ + lam * np.eye(A_.shape[1]), A_.T @ (Y_ - Y_.mean())), Y_.mean()

    def val(lam):
        w, b = fit(A[:k], Ytr[:k], lam)
        return float(((A[k:] @ w + b - Ytr[k:]) ** 2).mean())
    w, b = fit(A, Ytr, min((10.0 ** e for e in range(-1, 5)), key=val))
    return float(((B @ w + b - Yte) ** 2).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ts2vec", choices=["ts2vec"])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--max-min", type=float, default=60)
    a = ap.parse_args()
    seed_all()
    dev = device()
    run = Run("ts_ts2vec", "SSL", "S-train", a.max_min)
    seqs, mu, sd = load()
    vf_raw = {s: seqs[s][:, 0] * sd[0] + mu[0] for s in seqs}
    tr, te = list(range(16)), list(range(16, 21))
    enc = Enc().to(dev)
    Xa, Ya = probe_set(enc.eval(), seqs, tr, dev, vf_raw)
    Xb, Yb = probe_set(enc, seqs, te, dev, vf_raw)
    ref = ridge(Xa, Ya, Xb, Yb)
    opt = torch.optim.AdamW(enc.parameters(), 1e-3)
    rng = np.random.default_rng(777)
    L = 200
    enc.train()
    for step in range(1, a.steps + 1):
        batch = []
        for _ in range(16):
            s = rng.choice([u for u in tr if len(seqs[u]) > L])
            st = rng.integers(0, len(seqs[s]) - L)
            batch.append(seqs[s][st:st + L])
        x = torch.from_numpy(np.stack(batch)).to(dev)
        crop_l = rng.integers(40, L)
        left = rng.integers(0, L - crop_l + 1)
        right = left + crop_l
        a1 = rng.integers(0, left + 1)
        b2 = rng.integers(right, L + 1)
        m1 = (torch.rand(16, right - a1, device=dev) > 0.5).float()
        m2 = (torch.rand(16, b2 - left, device=dev) > 0.5).float()
        z1 = enc(x[:, a1:right], m1)[:, left - a1:]
        z2 = enc(x[:, left:b2], m2)[:, :crop_l]
        loss = hier_loss(F.normalize(z1, dim=2) * 4, F.normalize(z2, dim=2) * 4)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 25 == 0:
            run.log(step, loss=loss.item())
        if run.out_of_time():
            break
    enc.eval()
    Xa, Ya = probe_set(enc, seqs, tr, dev, vf_raw)
    Xb, Yb = probe_set(enc, seqs, te, dev, vf_raw)
    mse = ridge(Xa, Ya, Xb, Yb)
    conv = loss_decreased(run)
    ok = conv and mse < ref
    run.finish("pass" if ok else "fail", "converged, probe better than random-init" if ok else
               "no convergence / probe not better than random-init", "speed-forecast MSE (m/s)^2", mse, ref,
               f"{len(Ya)} train / {len(Yb)} test windows; target = mean forward speed over the next 10 steps; "
               f"steps {step}")


if __name__ == "__main__":
    main()
