"""W3 验收补件：MLP on 二维自造数据的 loss 曲线（对数纵轴）。

Run: open in VS Code, click Run.
Saves 07-mlp-classify/loss_curve.png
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
X = np.concatenate([x0, x1]); y = np.concatenate([np.zeros(n), np.ones(n)])
Xt = torch.tensor(X, dtype=torch.float32)
Yt = torch.tensor(y, dtype=torch.float32).view(-1, 1)

torch.manual_seed(0)
m = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1))
opt = torch.optim.SGD(m.parameters(), lr=0.1)
L = nn.MSELoss()

losses = []
for step in range(3000):
    opt.zero_grad()
    loss = L(m(Xt), Yt)
    loss.backward()
    opt.step()
    losses.append(loss.item())

print("初始 loss:", round(losses[0], 4))
print("25 步后 loss:", round(losses[24], 4))
print("最终 loss:", round(losses[-1], 6))

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(losses, lw=1.2)
ax.set_yscale("log")
ax.set_xlabel("step")
ax.set_ylabel("loss (log scale)")
ax.set_title("MLP 2->16->1 on 2D ring data: loss curve")
ax.annotate("step 25: %.4f" % losses[24], xy=(25, losses[24]),
            xytext=(500, losses[24] * 2.2),
            arrowprops=dict(arrowstyle="->", color="0.4"))
ax.annotate("final: %.6f" % losses[-1], xy=(3000, losses[-1]),
            xytext=(1800, losses[-1] * 12),
            arrowprops=dict(arrowstyle="->", color="0.4"))
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("07-mlp-classify/loss_curve.png", dpi=130)
print("saved 07-mlp-classify/loss_curve.png")
