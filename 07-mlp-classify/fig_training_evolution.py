"""反向传播之后：参数怎么一步步变，边界怎么长出来。

同一个模型，在第 0 / 25 / 200 / 3000 轮停下，画出当时的分数场 s(x) 和边界 s=0.5。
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

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1))
opt = torch.optim.SGD(model.parameters(), lr=0.1)
loss_fn = nn.MSELoss()

g = np.linspace(-2.3, 2.3, 300)
gx, gy = np.meshgrid(g, g)
G = torch.tensor(np.stack([gx.ravel(), gy.ravel()], axis=1), dtype=torch.float32)

snaps = {0: None, 25: None, 200: None, 3000: None}

def snapshot(step):
    with torch.no_grad():
        S = model(G).numpy().reshape(gx.shape)
        pred = (model(Xt) > 0.5).float()
        acc = (pred == Yt).float().mean().item()
        l = loss_fn(model(Xt), Yt).item()
        w_norm = sum(p.pow(2).sum().item() for p in model.parameters()) ** 0.5
    snaps[step] = (S, acc, l, w_norm)

total = 0
for target in sorted(snaps):
    if target > total:
        for _ in range(target - total):
            opt.zero_grad()
            loss = loss_fn(model(Xt), Yt)
            loss.backward()
            opt.step()
        total = target
    snapshot(target)
    S, acc, l, wn = snaps[target]
    print("step %4d: loss=%.4f  acc=%.3f  |theta|=%.2f  s范围[%.2f, %.2f]"
          % (target, l, acc, wn, S.min(), S.max()))

fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
for ax, target in zip(axes, sorted(snaps)):
    S, acc, l, wn = snaps[target]
    cf = ax.contourf(gx, gy, S, levels=20, cmap="RdBu")
    ax.contour(gx, gy, S, levels=[0.5], colors="k", linewidths=2)
    ax.scatter(x0[:, 0], x0[:, 1], s=4, c="tab:blue", edgecolors="none")
    ax.scatter(x1[:, 0], x1[:, 1], s=4, c="tab:orange", edgecolors="none")
    ax.set_title("step %d\nloss=%.3f  acc=%.2f" % (target, l, acc))
    ax.set_aspect("equal"); ax.set_xlim(-2.3, 2.3); ax.set_ylim(-2.3, 2.3)
    ax.set_xticks([-2, 0, 2]); ax.set_yticks([-2, 0, 2])
    fig.colorbar(cf, ax=ax, shrink=0.8)

plt.tight_layout()
plt.savefig("07-mlp-classify/training_evolution.png", dpi=120)
print("saved 07-mlp-classify/training_evolution.png")
