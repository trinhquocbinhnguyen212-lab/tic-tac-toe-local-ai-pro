import glob
import os
import sys
import time
import numpy as np

if len(sys.argv) < 3:
    print("usage: python train.py <NxN> <budget_sec> [hidden_dim] [batch_size]")
    sys.exit(1)

mode = sys.argv[1]
budget = float(sys.argv[2])
N = int(mode.split("x")[0])
C = N * N
H = int(sys.argv[3]) if len(sys.argv) >= 4 else 256
bs = int(sys.argv[4]) if len(sys.argv) >= 5 else 256
S = [2 * C, H, H, H, C]
rng = np.random.default_rng(7)


def syms(n):
    idx = np.arange(n * n).reshape(n, n)
    out = []
    for k in range(4):
        r = np.rot90(idx, k)
        out.append(r.ravel())
        out.append(np.fliplr(r).ravel())
    return np.array(out)


SY = syms(N)


def load_solver():
    L = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]
    won = lambda b: any(b[a] and b[a] == b[c] == b[d] for a, c, d in L)
    memo, data = {}, {}

    def val(b, i, me):
        nb = b[:i] + (me,) + b[i + 1:]
        if won(nb):
            return nb.count(0) + 1
        if 0 not in nb:
            return 0
        return -solve(nb, -me)

    def solve(b, me):
        if (b, me) not in memo:
            v = {i: val(b, i, me) for i in range(9) if not b[i]}
            best = max(v.values())
            memo[(b, me)] = best
            data[tuple(x * me for x in b)] = [i for i in v if v[i] == best]
        return memo[(b, me)]

    solve((0,) * 9, 1)
    B = np.zeros((len(data), 9), np.uint8)
    P = np.zeros((len(data), 9), np.float32)
    for n_idx, (b, best) in enumerate(data.items()):
        B[n_idx] = [0 if x == 0 else (1 if x == 1 else 2) for x in b]
        P[n_idx, best] = 1.0 / len(best)
    return B, P


def load_mcts():
    files = sorted(glob.glob(f"data/{mode}_*.bin"))
    if not files:
        raise FileNotFoundError(f"No training data found matching data/{mode}_*.bin")
    Bs, Ps = [], []
    rec = C + 4 * C
    for f in files:
        raw = np.fromfile(f, np.uint8)
        n_rec = len(raw) // rec
        if n_rec == 0:
            continue
        raw = raw[: n_rec * rec].reshape(n_rec, rec)
        Bs.append(raw[:, :C].copy())
        Ps.append(raw[:, C:].copy().view("<f4").reshape(n_rec, C))
    return np.concatenate(Bs), np.concatenate(Ps)


B, P = load_solver() if mode == "3x3" else load_mcts()
n = len(B)
perm = rng.permutation(n)
nv = max(200, min(n // 10, n // 20))
va, tr = perm[:nv], perm[nv:]


def enc(b):
    return np.concatenate([(b == 1), (b == 2)], axis=1).astype(np.float32)


def fwd(Wl, x):
    acts = [x]
    for l in range(4):
        z = acts[-1] @ Wl[2 * l].T + Wl[2 * l + 1]
        acts.append(np.maximum(z, 0.0) if l < 3 else z)
    return acts


def probs(z, b):
    masked = np.where(b == 0, z, -1e9)
    masked = masked - masked.max(axis=1, keepdims=True)
    e = np.exp(masked)
    return e / np.sum(e, axis=1, keepdims=True)


def eval_metrics(Wl, idx):
    b = B[idx]
    p = probs(fwd(Wl, enc(b))[-1], b)
    t = P[idx]
    pick = p.argmax(axis=1)
    agree_half = (t[np.arange(len(idx)), pick] >= 0.5 * t.max(axis=1)).mean()
    top1 = (pick == t.argmax(axis=1)).mean()
    ce = -(t * np.log(p + 1e-9)).sum(axis=1).mean()
    return float(agree_half), float(top1), float(ce)


def clip_grad(g, max_norm=5.0):
    norm = np.linalg.norm(g)
    if norm > max_norm:
        g = g * (max_norm / (norm + 1e-8))
    return g


ck = f"ck_{mode}.npz"
best_ck = f"best_ck_{mode}.npz"
if os.path.exists(ck):
    z = np.load(ck, allow_pickle=True)
    Wl = [z[f"w{i}"] for i in range(8)]
    M = [z[f"m{i}"] for i in range(8)]
    V = [z[f"v{i}"] for i in range(8)]
    t = int(z["t"])
    ep = int(z["ep"])
    best_val_ce = float(z["best_val_ce"]) if "best_val_ce" in z else float("inf")
else:
    Wl = []
    for a, c in zip(S, S[1:]):
        Wl.append(rng.normal(0, np.sqrt(2.0 / a), (c, a)).astype(np.float32))
        Wl.append(np.zeros(c, dtype=np.float32))
    M = [np.zeros_like(w) for w in Wl]
    V = [np.zeros_like(w) for w in Wl]
    t = 0
    ep = 0
    best_val_ce = float("inf")

print(f"{mode} params={sum(w.size for w in Wl)} samples={n} start_ep={ep}", flush=True)

t0 = time.time()
while time.time() - t0 < budget:
    idx = rng.permutation(tr)
    # Cosine-like decay with floor
    base_lr = 1e-3 if ep < 40 else (4e-4 if ep < 80 else 1.5e-4)
    lr = max(5e-5, base_lr * 0.5 * (1.0 + np.cos(np.pi * min(ep, 200) / 200.0)))
    tot_loss = 0.0
    cnt = 0

    for s in range(0, len(idx) - bs + 1, bs):
        j = idx[s : s + bs]
        sy = SY[rng.integers(0, len(SY), size=len(j))]
        b = np.take_along_axis(B[j], sy, axis=1)
        y = np.take_along_axis(P[j], sy, axis=1)
        x = enc(b)
        a = fwd(Wl, x)
        p = probs(a[-1], b)

        d = (p - y) / len(j)
        tot_loss += -(y * np.log(p + 1e-9)).sum() / len(j)
        cnt += 1

        G = [None] * 8
        for l in range(3, -1, -1):
            G[2 * l] = clip_grad(d.T @ a[l])
            G[2 * l + 1] = clip_grad(d.sum(axis=0))
            if l:
                d = (d @ Wl[2 * l]) * (a[l] > 0)

        t += 1
        bc1 = 1.0 - 0.9 ** t
        bc2 = 1.0 - 0.999 ** t
        for k in range(8):
            M[k] = 0.9 * M[k] + 0.1 * G[k]
            V[k] = 0.999 * V[k] + 0.001 * (G[k] * G[k])
            Wl[k] -= lr * (M[k] / bc1) / (np.sqrt(V[k] / bc2) + 1e-8)

        if time.time() - t0 > budget:
            break

    ep += 1
    if ep % 3 == 0 or time.time() - t0 >= budget:
        val_agree, val_top1, val_ce = eval_metrics(Wl, va)
        print(
            f"epoch {ep} loss={tot_loss / max(cnt, 1):.3f} "
            f"val_ce={val_ce:.3f} val_agree={val_agree:.3f} val_top1={val_top1:.3f}",
            flush=True,
        )
        if val_ce < best_val_ce:
            best_val_ce = val_ce
            np.savez(best_ck, ep=ep, val_ce=val_ce, **{f"w{i}": Wl[i] for i in range(8)})

np.savez(
    ck,
    t=t,
    ep=ep,
    best_val_ce=best_val_ce,
    **{f"w{i}": Wl[i] for i in range(8)},
    **{f"m{i}": M[i] for i in range(8)},
    **{f"v{i}": V[i] for i in range(8)},
)
tr_agree, tr_top1, tr_ce = eval_metrics(Wl, tr[: min(3000, len(tr))])
va_agree, va_top1, va_ce = eval_metrics(Wl, va)
print(
    f"saved {mode} epochs={ep} "
    f"val=(agree:{va_agree:.4f}, top1:{va_top1:.4f}, ce:{va_ce:.4f}) "
    f"train=(agree:{tr_agree:.4f}, top1:{tr_top1:.4f}, ce:{tr_ce:.4f})",
    flush=True,
)