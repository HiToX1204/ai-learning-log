"""单层 vs 双层，同一次前向 + 反向，逐项打印。

为了保证可比：两个网络共用同一个第一层 (W1,b1)，区别只在后面：
  单层: h1 (3 个数) --W3--> s
  双层: h1 (3 个数) --W2--> z2 --ReLU--> h2 (3 个数) --W4--> s

点 x=(1.0, 0.7)，正确答案 y=1。
"""

import numpy as np
import torch
import torch.nn as nn

np.set_printoptions(suppress=True, precision=4)
torch.manual_seed(0)

W1 = torch.randn(3, 2, dtype=torch.float64) * 0.8
b1 = torch.randn(3, dtype=torch.float64) * 0.3
W3 = torch.randn(1, 3, dtype=torch.float64) * 0.8   # 单层的输出层
b3 = torch.randn(1, dtype=torch.float64) * 0.3
W2 = torch.randn(3, 3, dtype=torch.float64) * 0.8   # 双层的第二组
b2 = torch.randn(3, dtype=torch.float64) * 0.3
W4 = torch.randn(1, 3, dtype=torch.float64) * 0.8   # 双层的输出层
b4 = torch.randn(1, dtype=torch.float64) * 0.3

x = torch.tensor([1.0, 0.7], dtype=torch.float64)
y = 1.0

print("=" * 70)
print("第一层参数（两个网络共用）")
print("W1 ="); print(W1.numpy())
print("b1 =", b1.numpy())
print()
print("z1 = W1 @ x + b1")
z1 = W1 @ x + b1
print("z1 =", z1.numpy())
h1 = torch.clamp(z1, min=0)
print("h1 = max(0, z1) =", h1.numpy())
print("第一层掩码 =", (z1 > 0).int().numpy())

print("=" * 70)
print("【单层】s = W3 @ h1 + b3")
print("W3 =", W3.numpy(), " b3 =", b3.numpy())
s1 = (W3 @ h1 + b3).squeeze()
L1 = (s1 - y) ** 2
print("s =", round(s1.item(), 5), "  loss =", round(L1.item(), 5))

print("=" * 70)
print("【双层】z2 = W2 @ h1 + b2,  h2 = max(0,z2),  s = W4 @ h2 + b4")
print("W2 ="); print(W2.numpy())
print("b2 =", b2.numpy())
z2 = W2 @ h1 + b2
print("z2 =", z2.numpy())
h2 = torch.clamp(z2, min=0)
print("h2 = max(0, z2) =", h2.numpy())
print("第二层掩码 =", (z2 > 0).int().numpy())
print("W4 =", W4.numpy(), " b4 =", b4.numpy())
s2 = (W4 @ h2 + b4).squeeze()
L2 = (s2 - y) ** 2
print("s =", round(s2.item(), 5), "  loss =", round(L2.item(), 5))

# ---------- 反向 ----------
print("=" * 70)
print("【反向·单层】共 4 组梯度")
ds1 = 2 * (s1 - y)
print("dL/ds = 2(s-y) =", round(ds1.item(), 5))
dW3 = ds1 * h1
db3 = ds1
dh1_1 = ds1 * W3.squeeze()
dz1_1 = dh1_1 * (z1 > 0).double()
dW1_1 = dz1_1[:, None] * x[None, :]
print("dL/dW3 =", dW3.numpy())
print("dL/db3 =", round(db3.item(), 5))
print("dL/dh1 =", dh1_1.numpy())
print("dL/dz1 =", dz1_1.numpy(), "(非活跃神经元被清零)")
print("dL/dW1 ="); print(dW1_1.numpy())

print("=" * 70)
print("【反向·双层】共 6 组梯度（多了 W2,b2）")
ds2 = 2 * (s2 - y)
print("dL/ds = 2(s-y) =", round(ds2.item(), 5))
dW4 = ds2 * h2
db4 = ds2
dh2 = ds2 * W4.squeeze()
dz2 = dh2 * (z2 > 0).double()
dW2 = dz2[:, None] * h1[None, :]
db2 = dz2
dh1_2 = W2.T @ dz2
dz1_2 = dh1_2 * (z1 > 0).double()
dW1_2 = dz1_2[:, None] * x[None, :]
print("dL/dW4 =", dW4.numpy())
print("dL/db4 =", round(db4.item(), 5))
print("dL/dh2 =", dh2.numpy())
print("dL/dz2 =", dz2.numpy())
print("dL/dW2 ="); print(dW2.numpy())
print("dL/db2 =", db2.numpy())
print("dL/dh1 =", dh1_2.numpy())
print("dL/dz1 =", dz1_2.numpy())
print("dL/dW1 ="); print(dW1_2.numpy())

print("=" * 70)
print("第一层梯度对比")
print("单层版 dL/dW1 ="); print(dW1_1.numpy())
print("双层版 dL/dW1 ="); print(dW1_2.numpy())
print("两者差的来源：双层多乘了 W2.T（dL/dh1 不同）")
print("单层 dL/dh1 =", dh1_1.numpy())
print("双层 dL/dh1 =", dh1_2.numpy())
print("W2.T @ dz2 =", (W2.T @ dz2).numpy())
