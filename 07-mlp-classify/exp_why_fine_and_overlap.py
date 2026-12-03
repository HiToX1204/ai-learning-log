"""回答问题：
Q1 为什么"数据多的地方切得细"？ -> 数各半径环里的区域密度
Q2 第二层那 16 条线，是不是和第一层重叠了？ -> 数每块里被几条第二层的"线"穿过

注意：第二层神经元的零集在 x 平面上不是直线，而是折线（每块里一段）。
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
Xnp = np.concatenate([x0, x1]); ynp = np.concatenate([np.zeros(n), np.ones(n)])
Xt = torch.tensor(Xnp, dtype=torch.float32)
Yt = torch.tensor(ynp, dtype=torch.float32).reshape(-1, 1)

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 1))
opt = torch.optim.SGD(model.parameters(), lr=0.1)
L = nn.MSELoss()
for _ in range(3000):
    opt.zero_grad(); loss = L(model(Xt), Yt); loss.backward(); opt.step()
print("loss =", round(loss.item(), 5))

g = np.linspace(-2.3, 2.3, 700)
gx, gy = np.meshgrid(g, g)
pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
P = torch.tensor(pts, dtype=torch.float32)

with torch.no_grad():
    z1 = model[0](P).numpy()
    h1 = np.maximum(z1, 0)
    z2 = model[2](torch.tensor(h1, dtype=torch.float32)).numpy()
    h2 = np.maximum(z2, 0)
    s = model[4](torch.tensor(h2, dtype=torch.float32)).numpy().ravel()

m1 = (z1 > 0)
m2 = (z2 > 0)
key1 = (m1 * (1 << np.arange(16))).sum(axis=1)
key2 = (m2 * (1 << np.arange(16))).sum(axis=1)

r = np.linalg.norm(pts, axis=1)
print()
print("Q1 各半径环里的区域密度（块数 / 每 0.5 半径带 / 每 1000 个网格点）:")
for lo, hi in [(0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 2.3)]:
    sel = (r >= lo) & (r < hi)
    if sel.sum() == 0: continue
    ncell = len(np.unique(key1[sel] * (1 << 16) + key2[sel]))
    print("  r in [%.1f,%.1f):  网格点 %6d   区域 %4d   密度 %.2f 块/千点"
          % (lo, hi, sel.sum(), ncell, 1000 * ncell / sel.sum()))

print()
print("Q2 第一层的每一块，被第二层的几条\"线\"穿过？")
u1 = np.unique(key1)
counts = []
for k in u1[::3]:           # 抽样，避免太慢
    sel = key1 == k
    if sel.sum() < 6: continue
    # 在这块里，每个第二层神经元的符号是否变过
    varying = (m2[sel].any(axis=0) & (~m2[sel]).any(axis=0)).sum()
    counts.append(varying)
counts = np.array(counts)
print("  抽样 %d 块" % len(counts))
print("  每块里\"变号\"的第二层神经元数: 最小 %d, 最大 %d, 平均 %.2f"
      % (counts.min(), counts.max(), counts.mean()))
print("  (第二层一共 16 个神经元)")
