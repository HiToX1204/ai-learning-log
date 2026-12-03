"""切口 A：深度到底买到了什么？

同一批数据、同样 3000 步、同样 lr=0.1，只改深度：
  d1: 2 -> 16 -> 1
  d2: 2 -> 16 -> 16 -> 1
  d3: 2 -> 16 -> 16 -> 16 -> 1

对每个模型测三件事：
  1. 平面上出现多少种"激活模式"（= 多少块线性区域，因为每块里 s 是一个一次函数）
  2. 决策边界由多少段直线组成（沿角度扫描，数激活模式切换次数）
  3. 参数量
"""

import numpy as np
import torch
import torch.nn as nn

# ---------------- data ----------------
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

def parts(model, P):
    """返回 (score, 激活模式打包成整数)  for P: (N,2)"""
    h = P
    total = 0
    layer_idx = 0
    w = (1 << torch.arange(16)).long().view(1, -1)
    for m in model:
        h = m(h)
        if isinstance(m, nn.ReLU):
            on = (h > 0).long()
            total = total + (on * w).sum(dim=1) * (1 << (16 * layer_idx))
            layer_idx += 1
    return h.squeeze(1), total

def train(depth, steps=3000, lr=0.1):
    torch.manual_seed(0)
    model = build(depth)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    L = nn.MSELoss()
    for _ in range(steps):
        opt.zero_grad()
        loss = L(model(Xt), Yt)
        loss.backward()
        opt.step()
    with torch.no_grad():
        s = model(Xt)
        acc = ((s > 0.5).float() == Yt).float().mean().item()
        l = L(s, Yt).item()
    return model, l, acc

# ---------------- grid ----------------
g = np.linspace(-2.3, 2.3, 400)
gx, gy = np.meshgrid(g, g)
P = torch.tensor(np.stack([gx.ravel(), gy.ravel()], axis=1), dtype=torch.float32)

# ---------------- 沿角度扫描边界（向量化二分） ----------------
thetas = np.linspace(0, 2 * np.pi, 4000)[:-1]
D = np.stack([np.cos(thetas), np.sin(thetas)], axis=1)          # (T,2)
lo = np.full(len(thetas), 0.05)
hi = np.full(len(thetas), 3.0)

def score_at(model, R):
    pts = torch.tensor(D * R[:, None], dtype=torch.float32)
    with torch.no_grad():
        return model(pts).squeeze(1).numpy() - 0.5

def mask_at(model, R):
    pts = torch.tensor(D * R[:, None], dtype=torch.float32)
    with torch.no_grad():
        _, bits = parts(model, pts)
        return bits.numpy()

results = []
for depth in (1, 2, 3):
    model, loss, acc = train(depth)
    with torch.no_grad():
        S, bits = parts(model, P)
        S = S.numpy(); bits = bits.numpy()
    n_regions = len(np.unique(bits))

    # 二分找 s=0.5
    flo = score_at(model, lo)
    fhi = score_at(model, hi)
    ok = flo * fhi < 0
    lo2, hi2 = lo[ok].copy(), hi[ok].copy()
    D2 = D[ok]
    for _ in range(50):
        mid = 0.5 * (lo2 + hi2)
        fm = score_at(model, mid)
        fm = fm[ok]
        f0 = score_at(model, lo2)
        left = f0 * fm <= 0
        hi2 = np.where(left, mid, hi2)
        lo2 = np.where(left, lo2, mid)
    R = 0.5 * (lo2 + hi2)
    mb = mask_at(model, R)
    changes = int((mb[1:] != mb[:-1]).sum()) + (0 if mb[0] == mb[-1] else 1)

    npar = sum(p.numel() for p in model.parameters())
    results.append((depth, npar, loss, acc, n_regions, changes, R.min(), R.max()))
    print("depth %d: 参数 %3d  loss %.4f  acc %.3f  线性区域 %5d  边界段数 %4d  半径 %.2f~%.2f"
          % (depth, npar, loss, acc, n_regions, changes, R.min(), R.max()))

print()
print("区域数随深度的倍数:", [round(results[i + 1][4] / results[i][4], 1) for i in range(len(results) - 1)])
print("参数随深度的倍数:  ", [round(results[i + 1][1] / results[i][1], 2) for i in range(len(results) - 1)])
