import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
V, D = 8, 4
B, N = 2, 5            # 一个 batch 2 句，每句 5 个 token

emb = nn.Embedding(V, D)
head = nn.Linear(D, V)

# 一个 batch 的输入（2 句 x 5 个词）
x = torch.randint(0, V, (B, N))
# 目标是"每个位置的下一个词"：把输入左移一格，最后一个位置填一个占位
y = torch.cat([x[:, 1:], torch.zeros(B, 1, dtype=torch.long)], dim=1)

print("输入 x 形状:", tuple(x.shape), " = (batch, seq_len)")
print("目标 y 形状:", tuple(y.shape), " = (batch, seq_len)")
print("x[0] =", x[0].tolist(), "-> y[0] =", y[0].tolist())
print()

h = emb(x)
logits = head(h)
print("logits 形状:", tuple(logits.shape), " = (batch, seq_len, V)")
print()

# loss：把所有 B*N 个位置拉平后求平均
loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
print("loss = %.4f  (标量)" % float(loss))
print("参与平均的位置数 = %d x %d = %d" % (B, N, B * N))

# 等价写法：说明 cross_entropy 内部就是拉平
loss2 = F.cross_entropy(logits.view(B * N, V), y.view(B * N))
print("拉平后算，结果一致:", abs(float(loss) - float(loss2)) < 1e-6)
print()

print("对照真实训练规模：")
for name, b, n, v in [("我们的 demo", 1, 3, 8),
                      ("CPU 小实验", 8, 128, 800),
                      ("GPT-2 论文", 512, 1024, 50257)]:
    print("  %-10s logits 形状 (%d, %d, %d)  每步 %d 个位置参与 loss" % (name, b, n, v, b * n))
