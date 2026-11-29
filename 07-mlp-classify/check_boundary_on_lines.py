"""两处待验证的说法：

A) "折角（顶点）落在某条 z_j = 0 上"        -> 应该成立
B) "黑边本身压在灰线上（沿 z_j=0 走）"      -> 应该不成立

验证办法：
- 取所有落在边界 s=0.5 附近的网格点
- 对每个点算 min_j |z_j|
   * 若顶点在灰线上，那么"边界点里 min_j|z_j| 很小的比例"应远高于随机点
- 对"边的中部"（min_j|z_j| 较大）的点，算该格子的斜率方向
      g_cell = sum_{j active} W2_j * w_j
  边界与 g_cell 垂直。如果 g_cell 与任何单个 w_j 都不平行，
  就说明"边"不是灰线，只是"折角"在灰线上。
"""

import numpy as np
import torch
import torch.nn as nn

# ---- 训练同一个模型 ----
rng = np.random.default_rng(0)
n = 200
r0 = rng.uniform(0, 1, n); t0 = rng.uniform(0, 2 * np.pi, n)
x0 = np.stack([r0 * np.cos(t0), r0 * np.sin(t0)], axis=1)
r1 = rng.uniform(1.4, 2.0, n); t1 = rng.uniform(0, 2 * np.pi, n)
x1 = np.stack([r1 * np.cos(t1), r1 * np.sin(t1)], axis=1)
X = np.concatenate([x0, x1]); y = np.concatenate([np.zeros(n), np.ones(n)])
Xt = torch.tensor(X, dtype=torch.float32)
Yt = torch.tensor(y, dtype=torch.float32).reshape(-1, 1)

torch.manual_seed(0)
m = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1))
opt = torch.optim.SGD(m.parameters(), lr=0.1)
L = nn.MSELoss()
for _ in range(3000):
    opt.zero_grad()
    l = L(m(Xt), Yt)
    l.backward()
    opt.step()

W1 = m[0].weight.detach().numpy()
b1 = m[0].bias.detach().numpy()
W2 = m[2].weight.detach().numpy().ravel()
b2 = m[2].bias.item()

# ---- 网格 ----
g = np.linspace(-1.6, 1.6, 801)
gx, gy = np.meshgrid(g, g)
P = np.stack([gx.ravel(), gy.ravel()], axis=1)
Z = P @ W1.T + b1
S = (np.maximum(Z, 0) @ W2 + b2).reshape(gx.shape)

on_boundary = (np.abs(S - 0.5) < 0.004).ravel()
Zb = Z[on_boundary]
min_abs_z = np.abs(Zb).min(axis=1)

print("边界附近网格点数:", on_boundary.sum())
print('A) 边界点里 "至少一个 z_j 接近 0"(<0.02) 的比例: %.1f%%'
      % (100 * (min_abs_z < 0.02).mean()))
print("   随机平面点的同一比例: %.1f%%"
      % (100 * (np.abs(Z[:20000]).min(axis=1) < 0.02).mean()))

# ---- B) 边的中部：临时斜率方向 ----
mid = (min_abs_z > 0.15)
Pm = P[on_boundary][mid]
Zm = Z[on_boundary][mid]
act = (Zm > 0).astype(float)
g_cell = act @ (W2[:, None] * W1)          # (n_mid, 2) 每个点所在格子的斜率方向

# 与每条灰线法向 w_j 的方向余弦
cos_all = []
for j in range(16):
    wj = W1[j]
    cos = np.abs((g_cell @ wj) / (np.linalg.norm(g_cell, axis=1) * np.linalg.norm(wj) + 1e-12))
    cos_all.append(cos)
cos_all = np.array(cos_all).T            # (n_mid, 16)
best = cos_all.max(axis=1)

print()
print("B) 边中部点数:", len(Pm))
print("   格子斜率方向与【任何单条灰线法向】的最大方向余弦：")
print("     中位数 %.3f, 90 分位 %.3f, 最大 %.3f" % (np.median(best), np.percentile(best, 90), best.max()))
print("   (若 = 1.000 表示边确实平行于某条灰线; 明显 < 1 表示不平行)")
print("   方向余弦 < 0.99 的比例: %.1f%%" % (100 * (best < 0.99).mean()))
