"""边界到底由几段组成？每段内部掩码是否固定？

做法：以原点为中心，按角度扫描。对每个角度 θ 用二分法找 r 使得 s(r cosθ, r sinθ)=0.5。
这样就沿着边界走了一圈，可以：
  1. 数"掩码发生切换"的次数 -> 段数
  2. 检查每段内部掩码是否真的不变
  3. 看 16 条灰线的方向聚成几簇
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

def s_of(pts):
    return np.maximum(pts @ W1.T + b1, 0) @ W2 + b2

def mask_of(pts):
    return (pts @ W1.T + b1) > 0

# ---- 1. 16 条灰线的方向聚成几簇 ----
ang = np.degrees(np.arctan2(W1[:, 1], W1[:, 0]))
ang = (ang + 180) % 180          # 直线方向，180 度周期
order = np.argsort(ang)
print("16 条灰线的方向(度, 0~180):")
print(np.round(ang[order], 1))
gaps = np.diff(np.r_[ang[order], ang[order][0] + 180])
print("相邻方向的间隔(度):", np.round(gaps, 1))
print("方向间隔 > 15 度的个数 = 簇数:", int((gaps > 15).sum()))

# ---- 2. 沿角度扫描边界，数段数 ----
thetas = np.linspace(0, 2 * np.pi, 2001)[:-1]
masks = []
radii = []
for th in thetas:
    d = np.array([np.cos(th), np.sin(th)])
    lo, hi = 0.05, 3.0
    # 找 s=0.5：先确认两端异号
    if (s_of(np.array([d * lo]))[0] - 0.5) * (s_of(np.array([d * hi]))[0] - 0.5) > 0:
        radii.append(np.nan); masks.append(None); continue
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if (s_of(np.array([d * mid]))[0] - 0.5) * (s_of(np.array([d * lo]))[0] - 0.5) <= 0:
            hi = mid
        else:
            lo = mid
    r = 0.5 * (lo + hi)
    radii.append(r)
    masks.append(mask_of(np.array([d * r]))[0])

valid = [i for i, mk in enumerate(masks) if mk is not None]
print()
print("扫到的边界点:", len(valid), "/", len(thetas), " 半径范围 %.2f ~ %.2f" % (np.nanmin(radii), np.nanmax(radii)))

changes = 0
for a, b in zip(valid[:-1], valid[1:]):
    if not np.array_equal(masks[a], masks[b]):
        changes += 1
if not np.array_equal(masks[valid[-1]], masks[valid[0]]):
    changes += 1
print("沿边界走一圈，掩码切换次数 =", changes, " -> 边界约由", changes, "段组成")

# ---- 3. 每段内部掩码是否真的不变 ----
seg_lens = []
cur = 0
for a, b in zip(valid[:-1], valid[1:]):
    if np.array_equal(masks[a], masks[b]):
        cur += 1
    else:
        seg_lens.append(cur + 1); cur = 0
seg_lens.append(cur + 1)
print("各段包含的采样点数:", seg_lens)
print("最短段点数:", min(seg_lens), "(若接近 1，可能是采样噪声而非真折角)")
