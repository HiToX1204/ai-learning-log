"""深度实验的"看得见版"：三条边界并排 + 把 81 块怎么变成 340 块拆开数。

左：depth1 的边界（16 段）
中：depth2 的边界（34 段）
右：depth3 的边界（46 段）

另外统计：depth2 里，第一层的每一块被第二层的线再切成几块。
"""

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)
n = 200
r0 = rng.uniform(0, 1, n); t0 = rng.uniform(0, 2 * np.pi, n)
x0 = np.stack([r0 * np.cos(t0), r0 * np.sin(t0)], axis=1)
r1 = rng.uniform(1.4, 2.0, n); t1 = rng.uniform(0, 2 * np.pi, n)
x1 = np.stack([r1 * np.cos(t1), r1 * np.sin(t1)], axis=1)
Xnp = np.concatenate([x0, x1]); ynp = np.concatenate([np.zeros(n), np.ones(n)])
Xt = torch.tensor(Xnp, dtype=torch.float32)
Yt = torch.tensor(ynp, dtype=torch.float32).reshape(-1, 1)

def build(depth):
    layers, last = [], 2
    for _ in range(depth):
        layers += [nn.Linear(last, 16), nn.ReLU()]
        last = 16
    layers += [nn.Linear(last, 1)]
    return nn.Sequential(*layers)

def train(depth, steps=3000, lr=0.1):
    torch.manual_seed(0)
    m = build(depth)
    opt = torch.optim.SGD(m.parameters(), lr=lr)
    L = nn.MSELoss()
    for _ in range(steps):
        opt.zero_grad()
        loss = L(m(Xt), Yt); loss.backward(); opt.step()
    with torch.no_grad():
        ll = L(m(Xt), Yt).item()
    return m, ll

def layer_masks(model, P):
    """返回 list：每一层 ReLU 的 0/1 掩码 (N,16)"""
    h = P; out = []
    for mod in model:
        h = mod(h)
        if isinstance(mod, nn.ReLU):
            out.append((h > 0).numpy())
    return out

g = np.linspace(-2.3, 2.3, 360)
gx, gy = np.meshgrid(g, g)
P = torch.tensor(np.stack([gx.ravel(), gy.ravel()], axis=1), dtype=torch.float32)

models, losses = {}, {}
for d in (1, 2, 3):
    models[d], losses[d] = train(d)

# ---------- 拆解 depth2：81 块怎么变 340 块 ----------
m2 = models[2]
with torch.no_grad():
    S2 = m2(P).squeeze(1).numpy().reshape(gx.shape)
lm = layer_masks(m2, P)
key1 = (lm[0] * (1 << np.arange(16))).sum(axis=1)
key2 = (lm[1] * (1 << np.arange(16))).sum(axis=1)
u1 = np.unique(key1)
per_cell = []
for k in u1:
    sel = key1 == k
    per_cell.append(len(np.unique(key2[sel])))
per_cell = np.array(per_cell)
print("depth2: 第一层有 %d 块" % len(u1))
print("第二层把这些块再切：每块被切成 1~%d 块，平均 %.2f 块" % (per_cell.max(), per_cell.mean()))
print("合计 %d x %.2f ≈ %d 块" % (len(u1), per_cell.mean(), int(len(u1) * per_cell.mean())))
print("实际总块数:", len(np.unique(key1 * (1 << 16) + key2)))

# ---------- 画三条边界 ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
for ax, d in zip(axes, (1, 2, 3)):
    m = models[d]
    with torch.no_grad():
        S = m(P).squeeze(1).numpy().reshape(gx.shape)
    ax.contourf(gx, gy, S, levels=20, cmap="RdBu", alpha=0.55)
    ax.contour(gx, gy, S, levels=[0.5], colors="k", linewidths=2.2)
    ax.scatter(x0[:, 0], x0[:, 1], s=3, c="tab:blue", edgecolors="none")
    ax.scatter(x1[:, 0], x1[:, 1], s=3, c="tab:orange", edgecolors="none")
    ax.set_title("depth %d  (loss %.4f)" % (d, losses[d]))
    ax.set_aspect("equal"); ax.set_xlim(-2.3, 2.3); ax.set_ylim(-2.3, 2.3)
    ax.set_xticks([-2, 0, 2]); ax.set_yticks([-2, 0, 2])

plt.tight_layout()
plt.savefig("07-mlp-classify/depth_boundaries.png", dpi=125)
print("saved 07-mlp-classify/depth_boundaries.png")
