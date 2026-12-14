"""完整数据流全程：从 "the cat sat" 到 一个 loss，每一步的数字都打出来。

任务设定：看 "the cat"，预测下一个词（正确答案 "sat"）。

Run: open in VS Code, click Run.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)

vocab = ["the", "cat", "sat", "on", "mat", "dog", "and", "sleeping"]
w2i = {w: i for i, w in enumerate(vocab)}
D = 4


def r(v, n=3):
    return [round(float(x), n) for x in v]


print("=" * 70)
print("【站 0】原始输入")
print("=" * 70)
text = "the cat sat"
print("一句话:", repr(text))
print("按空格切成 3 个词:", text.split())

print()
print("=" * 70)
print("【站 1】tokenizer：词 -> id")
print("=" * 70)
print("词表（8 个词，id 就是它在表里的位置）:")
for w, i in w2i.items():
    print("   %-9s -> %d" % (w, i))
ids = [w2i[w] for w in text.split()]
print("查表得到:", ids, " 形状 (3,)")
print("注意：id 只是编号，没有大小含义（cat=1 不比 the=0 '大'）")

print()
print("=" * 70)
print("【站 2】embedding：id -> 4 维向量（查表，取行）")
print("=" * 70)
emb = nn.Embedding(len(vocab), D)
print("embedding 表本身（8 行 x 4 列，一开始是随机数）:")
for i, w in enumerate(vocab):
    print("   行%d  %-9s %s" % (i, w, r(emb.weight[i])))
X = emb(torch.tensor(ids))
print("查表结果 X（就是把第 0、1、2 行抄出来）:")
for i in range(3):
    print("   X[%d] = 行%d = %s" % (i, ids[i], r(X[i])))
print("X 形状:", tuple(X.shape), " = 3 个词 x 4 维")

print()
print("=" * 70)
print("【站 3a】attention 第一步：每个词乘三个矩阵，得到 q / k / v")
print("=" * 70)
Wq = nn.Linear(D, D, bias=False)
Wk = nn.Linear(D, D, bias=False)
Wv = nn.Linear(D, D, bias=False)
Q, K, V = Wq(X), Wk(X), Wv(X)
print("Wq 矩阵（4x4）:")
for row in Wq.weight:
    print("   ", r(row))
print("cat 的 q = X[1] 乘 Wq :", r(Q[1]))
print("cat 的 k = X[1] 乘 Wk :", r(K[1]))
print("cat 的 v = X[1] 乘 Wv :", r(V[1]))
print("Q/K/V 形状:", tuple(Q.shape), tuple(K.shape), tuple(V.shape))

print()
print("=" * 70)
print("【站 3b】attention 第二步：算相关分（q 点乘 k，再除以 sqrt(d)）")
print("=" * 70)
print("以 cat 为例，拿它的 q 去和三个词的 k 点乘：")
for j, w in enumerate(text.split()):
    dot = sum(float(Q[1][i]) * float(K[j][i]) for i in range(D))
    print("   cat . %-9s = %s  点乘=%.3f  除以sqrt(4)=%.3f" % (
        w, " + ".join("%.2f*%.2f" % (Q[1][i], K[j][i]) for i in range(D)), dot, dot / 2))
scores = Q @ K.transpose(0, 1) / math.sqrt(D)
print("完整分数矩阵（3x3，每行一个词，每列一个被看的词）:")
for i in range(3):
    print("   %-4s %s" % (text.split()[i], r(scores[i])))

print()
print("=" * 70)
print("【站 3c】attention 第三步：softmax 把分数变成权重（每行和为 1）")
print("=" * 70)
for i in range(3):
    e = [math.exp(float(s)) for s in scores[i]]
    s = sum(e)
    w = [v / s for v in e]
    print("   %-4s: 分数 %s -> 指数 %s -> 和 %.3f -> 权重 %s (和=%.3f)" % (
        text.split()[i], r(scores[i], 2), r(e, 3), s, r(w, 3), sum(w)))
attn = F.softmax(scores, dim=1)

print()
print("=" * 70)
print("【站 3d】attention 第四步：按权重把 v 加起来（更新 cat 的向量）")
print("=" * 70)
print("cat 这一行的权重:", r(attn[1], 3))
for j, w in enumerate(text.split()):
    print("   %.3f * v[%s] = %.3f * %s" % (attn[1][j], w, attn[1][j], r(V[j])))
ctx = attn @ V
print("三项相加 -> cat 的新向量:", r(ctx[1]))
print("对比：cat 更新前 (X[1]) =", r(X[1]))
print("（完全变了，因为它混进了 the 和 sat 的内容）")

print()
print("=" * 70)
print("【站 4a】线性层：4 维向量 -> 8 个词各一个打分")
print("=" * 70)
head = nn.Linear(D, len(vocab))
logits = head(ctx)
print("head 的权重矩阵形状:", tuple(head.weight.shape), "（8 个词 x 4 维）")
print("head 的 bias 形状:", tuple(head.bias.shape), "（8 个词各一个偏置）")
print("拿 cat 的新向量算 'sat' 这个词的打分:")
w_sat = head.weight[w2i["sat"]]
terms = " + ".join("%.2f*%.2f" % (float(ctx[1][i]), float(w_sat[i])) for i in range(D))
dot = sum(float(ctx[1][i]) * float(w_sat[i]) for i in range(D))
print("   %s = %.3f" % (terms, dot))
print("   加上 bias %.3f -> %.3f" % (float(head.bias[w2i["sat"]]), float(logits[1][w2i["sat"]])))
print()
print("cat 这一行 8 个词的打分:")
for w, s in zip(vocab, logits[1]):
    print("   %-9s %6.2f" % (w, float(s)))

print()
print("=" * 70)
print("【站 4b】softmax：8 个打分 -> 8 个概率（和为 1）")
print("=" * 70)
probs = F.softmax(logits[1], dim=0)
print("打分 -> 概率:")
for w, s, p in zip(vocab, logits[1], probs):
    print("   %-9s 打分 %6.2f -> 概率 %.4f" % (w, float(s), float(p)))
print("概率之和: %.4f" % float(probs.sum()))

print()
print("=" * 70)
print("【站 5】交叉熵：看正确答案 'sat' 拿到多少概率")
print("=" * 70)
t = w2i["sat"]
p_correct = float(probs[t])
print("正确答案 = sat (id=%d)，模型给它概率 %.4f" % (t, p_correct))
print("loss = -ln(%.4f) = %.4f" % (p_correct, -math.log(p_correct)))
print("PyTorch 对拍 F.cross_entropy = %.4f" % float(F.cross_entropy(logits[1:2], torch.tensor([t]))))
print()
print("推理时（不是训练）：取概率最大的词 = %r (概率 %.4f)" % (
    vocab[int(probs.argmax())], float(probs.max())))
print("训练时：用 loss=%.4f 反向传播，把 p(sat) 推大" % -math.log(p_correct))
