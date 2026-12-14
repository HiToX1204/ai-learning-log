import math

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
vocab = ["the", "cat", "sat", "on", "mat", "dog", "and", "sleeping"]
D = 4
emb = nn.Embedding(len(vocab), D)
Wq = nn.Linear(D, D, bias=False)
Wk = nn.Linear(D, D, bias=False)
Wv = nn.Linear(D, D, bias=False)
head = nn.Linear(D, len(vocab))


def run(ids, label):
    X = emb(torch.tensor(ids))
    Q, K, V = Wq(X), Wk(X), Wv(X)
    attn = F.softmax(Q @ K.transpose(0, 1) / math.sqrt(D), dim=1)
    ctx = attn @ V
    print("%-22s ctx[0] = %s" % (label, [round(float(v), 3) for v in ctx[0]]))
    return ctx


print("参数总量:", sum(p.numel() for p in [emb.weight, Wq.weight, Wk.weight, Wv.weight, head.weight, head.bias]))
print("参数校验和（换输入前）:", round(float(Wq.weight.sum() + head.weight.sum()), 6))
print()

run([0, 1, 2], "the cat sat")
run([4, 5, 0], "mat dog the")

print()
print("参数校验和（换输入后）:", round(float(Wq.weight.sum() + head.weight.sum()), 6))
print("-> 完全相同：参数在两次前向里没有任何变化")
print()
print("但中间结果变了：ctx 是每次现算的")
