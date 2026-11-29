"""检查：边界段中部的点上，到底有几个神经元在发声？
如果只有 1 个，那么该段的法向 = W2_j * w_j，恰好与灰线 j 平行 -> cos = 1.000 是合理的。
"""

import numpy as np
import torch
import torch.nn as nn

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
    l = L(m(Xt), Yt); l.backward(); opt.step()

W1 = m[0].weight.detach().numpy(); b1 = m[0].bias.detach().numpy()
W2 = m[2].weight.detach().numpy().ravel(); b2 = m[2].bias.item()

g = np.linspace(-1.6, 1.6, 801)
gx, gy = np.meshgrid(g, g)
P = np.stack([gx.ravel(), gy.ravel()], axis=1)
Z = P @ W1.T + b1
S = (np.maximum(Z, 0) @ W2 + b2).reshape(gx.shape)

onb = (np.abs(S - 0.5) < 0.004).ravel()
Zb = Z[onb]
min_abs_z = np.abs(Zb).min(axis=1)
mid = min_abs_z > 0.15
Zm = Zb[mid]
Pm = P[onb][mid]
n_active = (Zm > 0).sum(axis=1)

print("边界点总数 %d, 其中'段中部'(min|z_j|>0.15) %d 个" % (onb.sum(), mid.sum()))
print("段中部的活跃神经元个数: 均值 %.2f, 最小 %d, 最大 %d" % (n_active.mean(), n_active.min(), n_active.max()))
print("活跃数分布:", np.bincount(n_active))
print()

act = (Zm > 0).astype(float)
g_cell = act @ (W2[:, None] * W1)          # 该点所在格子的斜率方向
print("前 5 个段中部点：")
for i in range(5):
    idx = np.where(act[i] > 0)[0]
    print("  点", np.round(Pm[i], 2), " 活跃神经元", idx.tolist())
    print("    g_cell =", np.round(g_cell[i], 4), " 活跃的 w_j:", np.round(W1[idx], 3).tolist())
