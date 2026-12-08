"""复习：正则化（weight_decay）与早停的代码实现。

Part A：三种 weight_decay，看测试准确率与参数长度
Part B：早停——每 50 步测验证集，存最好那套参数，最后恢复它
Part C：patience 版本（连续 5 次不进步就停）

Run: open in VS Code, click Run.
"""

import numpy as np
import torch
import torch.nn as nn


# ---------- 数据 ----------
def make(seed, n=200):
    rng = np.random.default_rng(seed)
    r0 = rng.uniform(0, 1, n); t0 = rng.uniform(0, 2 * np.pi, n)
    x0 = np.stack([r0 * np.cos(t0), r0 * np.sin(t0)], axis=1)
    r1 = rng.uniform(1.4, 2.0, n); t1 = rng.uniform(0, 2 * np.pi, n)
    x1 = np.stack([r1 * np.cos(t1), r1 * np.sin(t1)], axis=1)
    return np.concatenate([x0, x1]), np.concatenate([np.zeros(n), np.ones(n)])


X, y = make(0)                 # 主数据集
Xte, yte = make(12345)         # 独立测试集（另一个种子生成）
rng = np.random.default_rng(0)
perm = rng.permutation(400)
tr = perm[:20]                 # 训练：20 个点
va = perm[20:200]              # 验证：180 个点（与训练不重叠）

ytr = y[tr].copy()
bad = rng.permutation(20)[:10]  # 故意改反 10 个标签
ytr[bad] = 1 - ytr[bad]

Xt = torch.tensor(X[tr], dtype=torch.float32)
Yt = torch.tensor(ytr, dtype=torch.float32).view(-1, 1)
Xva = torch.tensor(X[va], dtype=torch.float32)
Yva = torch.tensor(y[va], dtype=torch.float32).view(-1, 1)
Xte_t = torch.tensor(Xte, dtype=torch.float32)
Yte_t = torch.tensor(yte, dtype=torch.float32).view(-1, 1)

L = nn.MSELoss()


def acc(m, xb, yb):
    with torch.no_grad():
        return ((m(xb) > 0.5).float() == yb).float().mean().item()


def build():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 1))


# ---------- Part A：weight_decay ----------
print("=" * 60)
print("Part A: weight_decay 三种取值（跑满 3000 步）")
print("  wd      训练acc   测试acc   参数总长度")
for wd in (0.0, 0.001, 0.1):
    m = build()
    opt = torch.optim.SGD(m.parameters(), lr=0.1, weight_decay=wd)
    for _ in range(3000):
        opt.zero_grad()
        loss = L(m(Xt), Yt)
        loss.backward()
        opt.step()
    norm = sum(p.pow(2).sum() for p in m.parameters()).sqrt().item()
    print("  %-7.3f %8.3f %9.3f %11.2f" % (wd, acc(m, Xt, Yt), acc(m, Xte_t, Yte_t), norm))

# ---------- Part B：早停 ----------
print()
print("=" * 60)
print("Part B: 早停（每 50 步测验证集，存最好那套）")
m = build()
opt = torch.optim.SGD(m.parameters(), lr=0.1)

best_val = -1.0
best_step = 0
best_state = None

for step in range(1, 3001):
    opt.zero_grad()
    loss = L(m(Xt), Yt)
    loss.backward()
    opt.step()

    if step % 50 == 0:
        v = acc(m, Xva, Yva)
        if v > best_val:
            best_val = v
            best_step = step
            best_state = {k: t.clone() for k, t in m.state_dict().items()}

print("  最好的验证时刻: step=%d, val=%.3f" % (best_step, best_val))
print("  训满 3000 步的测试acc = %.3f" % acc(m, Xte_t, Yte_t))

m.load_state_dict(best_state)          # 恢复最好那套
print("  早停恢复后的测试acc   = %.3f" % acc(m, Xte_t, Yte_t))

# ---------- Part C：patience ----------
print()
print("=" * 60)
print("Part C: patience=5（验证连续 5 次没进步就停）")
m = build()
opt = torch.optim.SGD(m.parameters(), lr=0.1)
best_val, best_state, wait = -1.0, None, 0

for step in range(1, 3001):
    opt.zero_grad()
    loss = L(m(Xt), Yt)
    loss.backward()
    opt.step()

    if step % 50 == 0:
        v = acc(m, Xva, Yva)
        if v > best_val:
            best_val, wait = v, 0
            best_state = {k: t.clone() for k, t in m.state_dict().items()}
        else:
            wait += 1
            if wait >= 5:
                print("  在第 %d 步提前停下（连续 5 次没进步）" % step)
                break

m.load_state_dict(best_state)
print("  提前停下 + 恢复最好参数: val=%.3f, 测试acc=%.3f" % (best_val, acc(m, Xte_t, Yte_t)))
