import math

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
vocab = ["the", "cat", "sat", "on", "mat", "dog", "and", "sleeping"]
V, D = len(vocab), 4
w2i = {w: i for i, w in enumerate(vocab)}

# 训练样本：输入 3 个词，目标 = 每个位置的下一个词（错位一格）
inputs = ["the", "cat", "sat"]
targets = ["cat", "sat", "sleeping"]     # 每个位置都有自己的正确答案

emb = nn.Embedding(V, D)
Wq = nn.Linear(D, D, bias=False)
Wk = nn.Linear(D, D, bias=False)
Wv = nn.Linear(D, D, bias=False)
head = nn.Linear(D, V)

ids = [w2i[w] for w in inputs]
X = emb(torch.tensor(ids))
Q, K, Vv = Wq(X), Wk(X), Wv(X)
A = F.softmax(Q @ K.transpose(0, 1) / math.sqrt(D), dim=1)
H = A @ Vv
Z = head(H)
P = F.softmax(Z, dim=1)

print("每个位置一套概率，各自找自己的答案：")
print()
losses = []
for i, w in enumerate(inputs):
    t = w2i[targets[i]]
    p_correct = float(P[i][t])
    l = -math.log(p_correct)
    losses.append(l)
    top = vocab[int(P[i].argmax())]
    print("  位置%d %-4s -> 正确答案 %-9s (概率 %.4f)  loss=%.4f   模型猜: %s" % (
        i + 1, w, targets[i], p_correct, l, top))

print()
print("三个位置各有一个 loss:", [round(x, 4) for x in losses])
print("总 loss（平均）= %.4f" % (sum(losses) / len(losses)))
print("PyTorch 验证 F.cross_entropy = %.4f" % float(
    F.cross_entropy(Z, torch.tensor([w2i[t] for t in targets]))))
print()
print("推理（生成）时只需要最后一个位置:")
print("  sat 后面接什么？ ->", " ".join("%s %.3f" % (w, float(p)) for w, p in zip(vocab, P[2])))
print("  取最大:", vocab[int(P[2].argmax())])
