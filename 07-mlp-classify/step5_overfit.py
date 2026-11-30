"""造真正的过拟合：让训练标签里掺噪声。

模型如果只是学到"内圈=0、外圈=1"这条规则，验证集会很好；
如果它开始记住"这几个点被我改过标签"，训练集照样100%，验证集就掉。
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

perm = rng.permutation(len(X))
tr = perm[:20]
Xv = torch.tensor(X[perm[20:]], dtype=torch.float32)
Yv = torch.tensor(y[perm[20:]], dtype=torch.float32).view(-1, 1)
Xa = torch.tensor(X, dtype=torch.float32)
Ya = torch.tensor(y, dtype=torch.float32).view(-1, 1)
L = nn.MSELoss()

def acc(m, xb, yb):
    with torch.no_grad():
        return ((m(xb) > 0.5).float() == yb).float().mean().item()

def run(hidden, tx, ty, steps=3000, lr=0.1, seed=0):
    torch.manual_seed(seed)
    m = nn.Sequential(nn.Linear(2, hidden), nn.ReLU(), nn.Linear(hidden, 1))
    opt = torch.optim.SGD(m.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss = L(m(tx), ty)
        loss.backward()
        opt.step()
    return m, acc(m, tx, ty), acc(m, Xv, Yv), loss.item()

print("训练集固定 20 个点；'噪声'= 把这 20 个点里若干标签故意改反")
print()
print(" 实验                                     参数量  训练loss  训练acc  验证acc")
for nflip, hidden, tag in ((0, 64, "干净标签   2->64->1"),
                           (5, 64, "改反 5 个  2->64->1"),
                           (10, 64, "改反 10 个 2->64->1"),
                           (10, 4, "改反 10 个 2->4->1  "),
                           (10, 256, "改反 10 个 2->256->1")):
    ytr = y[tr].copy()
    idx = rng.permutation(20)[:nflip]
    ytr[idx] = 1 - ytr[idx]
    Xt = torch.tensor(X[tr], dtype=torch.float32)
    Yt = torch.tensor(ytr, dtype=torch.float32).view(-1, 1)
    m, a_tr, a_va, l = run(hidden, Xt, Yt)
    np_ = sum(p.numel() for p in m.parameters())
    print(" %-38s %5d  %8.4f  %7.3f  %7.3f" % (tag, np_, l, a_tr, a_va))

print()
print("对照：用全部 400 个点训练（标签同样改反 10 个）")
ytr = y.copy(); idx = rng.permutation(20)[:10]
ytr[tr[idx]] = 1 - ytr[tr[idx]]
Ya2 = torch.tensor(ytr, dtype=torch.float32).view(-1, 1)
m, a_tr, a_va, l = run(64, Xa, Ya2)
print(" 2->64->1 全 400 点: 训练acc %.3f  验证acc %.3f" % (a_tr, a_va))
