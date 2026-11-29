"""矩阵视角（修正版）

左：16 条 z_j=0 直线（灰）+ 决策边界 s=0.5（黑粗）+ 折角（红点）
右：按掩码分区的格子（81 种掩码，每种一个颜色）+ 边界

修正了两个错误：
  1. 原来的颜色表只有 20 色循环 -> "一种颜色 = 一个掩码" 是假的。现在按 81 种掩码给 81 种色。
  2. 原来的说法"黑边压在灰线上"是错的 -> 只有**折角（红点）**落在灰线上；
     边本身的方向由该段"活跃神经元的加权和"决定，一般不与任何单条灰线一致。

Run: open in VS Code, click Run.
Saves 07-mlp-classify/mask_regions.png
"""

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb

# ---------------- data + train ----------------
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
for _ in range(3000):
    opt.zero_grad()
    loss = loss_fn(model(Xt), Yt)
    loss.backward()
    opt.step()

W1 = model[0].weight.detach().numpy()
b1 = model[0].bias.detach().numpy()
W2 = model[2].weight.detach().numpy().ravel()
b2 = model[2].bias.item()

def s_of(P):
    return np.maximum(P @ W1.T + b1, 0) @ W2 + b2

def mask_of(P):
    return P @ W1.T + b1 > 0

# ---------------- grid ----------------
g = np.linspace(-2.3, 2.3, 500)
gx, gy = np.meshgrid(g, g)
P = np.stack([gx.ravel(), gy.ravel()], axis=1)
Z = P @ W1.T + b1
active = Z > 0
S = (np.maximum(Z, 0) @ W2 + b2).reshape(gx.shape)
bits = (active.astype(np.int64) * (1 << np.arange(16))).sum(axis=1)
uniq, mid_id = np.unique(bits, return_inverse=True)
mid_id = mid_id.reshape(gx.shape)

# ---------------- boundary vertices (mask changes) ----------------
thetas = np.linspace(0, 2 * np.pi, 3000)[:-1]
verts, masks = [], []
for th in thetas:
    d = np.array([np.cos(th), np.sin(th)])
    lo, hi = 0.05, 3.0
    f = lambda r: s_of(np.array([d * r]))[0] - 0.5
    if f(lo) * f(hi) > 0:
        continue
    for _ in range(60):
        m_ = 0.5 * (lo + hi)
        if f(m_) * f(lo) <= 0:
            hi = m_
        else:
            lo = m_
    r = 0.5 * (lo + hi)
    verts.append(d * r)
    masks.append(mask_of(np.array([d * r]))[0])
verts = np.array(verts)
changes = [i for i in range(1, len(masks)) if not np.array_equal(masks[i], masks[i - 1])]

print("平面上的掩码种类: %d （理论上限 65536）" % len(uniq))
print("边界采点数: %d, 掩码切换次数: %d" % (len(verts), len(changes)))
print("-> 边界由约 %d 段直线组成" % len(changes))

# 每段活跃神经元个数
seg_active = []
prev = 0
for c in changes + [len(masks)]:
    seg_active.append(int(masks[prev].sum()))
    prev = c
print("各段的活跃神经元个数:", seg_active)

# ---------------- 颜色：81 种掩码各自一种色 ----------------
hues = (np.arange(len(uniq)) * 0.61803398875) % 1.0   # 黄金角散布，颜色尽量不撞
colors = hsv_to_rgb(np.stack([hues, np.full_like(hues, 0.55), np.full_like(hues, 0.95)], axis=1))

fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))

# 左：直线 + 边界 + 折角
ax = axes[0]
for j in range(16):
    xs = np.array([-2.3, 2.3])
    if abs(W1[j, 1]) > 1e-6:
        ys = -(W1[j, 0] * xs + b1[j]) / W1[j, 1]
        ax.plot(xs, ys, color="0.65", lw=0.9, zorder=1)
ax.contour(gx, gy, S, levels=[0.5], colors="k", linewidths=3, zorder=3)
ax.scatter(verts[changes, 0], verts[changes, 1], s=55, c="red", zorder=5,
           edgecolors="white", linewidths=1.2, label="vertices (mask switches)")
ax.scatter(x0[:, 0], x0[:, 1], s=5, c="tab:blue", edgecolors="none", zorder=2)
ax.scatter(x1[:, 0], x1[:, 1], s=5, c="tab:orange", edgecolors="none", zorder=2)
ax.set_title("16 lines $z_j=0$ (grey) + boundary (black)\nred dots = vertices, they sit ON grey lines")
ax.set_xlim(-2.3, 2.3); ax.set_ylim(-2.3, 2.3); ax.set_aspect("equal")
ax.set_xlabel("x1"); ax.set_ylabel("x2"); ax.legend(loc="lower left", fontsize=8)

# 右：掩码分区
ax = axes[1]
img = np.zeros((*mid_id.shape, 3))
for k in range(len(uniq)):
    img[mid_id == k] = colors[k]
ax.imshow(img, extent=[-2.3, 2.3, -2.3, 2.3], origin="lower", zorder=1)
ax.contour(gx, gy, S, levels=[0.5], colors="k", linewidths=3, zorder=3)
ax.scatter(verts[changes, 0], verts[changes, 1], s=55, c="red", zorder=5,
           edgecolors="white", linewidths=1.2)
ax.set_title("one colour = one distinct mask (%d kinds here)\nblack line = boundary, red = corners" % len(uniq))
ax.set_xlim(-2.3, 2.3); ax.set_ylim(-2.3, 2.3); ax.set_aspect("equal")
ax.set_xlabel("x1")

plt.tight_layout()
plt.savefig("07-mlp-classify/mask_regions.png", dpi=130)
print("saved 07-mlp-classify/mask_regions.png")
