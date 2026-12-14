import math
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)

vocab = ["the", "cat", "sat", "on", "mat", "dog", "and", "sleeping"]
w2i = {w: i for i, w in enumerate(vocab)}
sentence = "the cat sat"
ids = [w2i[w] for w in sentence.split()]
D = 4

print("=== ① tokenizer ===")
print("句子:", sentence, "-> ids:", ids, [(w, w2i[w]) for w in sentence.split()])

emb = nn.Embedding(len(vocab), D)
X = emb(torch.tensor(ids))
print()
print("=== ② embedding ===")
print("X 形状:", tuple(X.shape))
for i, w in enumerate(sentence.split()):
    print("  %-9s id=%d -> %s" % (w, ids[i], [round(float(v), 2) for v in X[i]]))

Wq = nn.Linear(D, D, bias=False)
Wk = nn.Linear(D, D, bias=False)
Wv = nn.Linear(D, D, bias=False)
Q, K, V = Wq(X), Wk(X), Wv(X)
print()
print("=== ③ attention ===")
print("Q/K/V 形状:", tuple(Q.shape), tuple(K.shape), tuple(V.shape))
print("Q[cat] =", [round(float(v), 2) for v in Q[1]])
print("K[the] =", [round(float(v), 2) for v in K[0]])
print("K[cat] =", [round(float(v), 2) for v in K[1]])
print("K[sat] =", [round(float(v), 2) for v in K[2]])

scores = Q @ K.transpose(0, 1) / math.sqrt(D)
print()
print("相关分（未 softmax）分数矩阵 3x3:")
for i in range(3):
    print("   %-4s %s" % (sentence.split()[i], [round(float(v), 2) for v in scores[i]]))

attn = F.softmax(scores, dim=1)
print("权重（每行和 = 1）:")
for i in range(3):
    print("   %-4s %s  和=%.3f" % (sentence.split()[i], [round(float(v), 3) for v in attn[i]], float(attn[i].sum())))

ctx = attn @ V
print("带上下文的新向量 ctx 形状:", tuple(ctx.shape))
old_cat = [round(float(v), 2) for v in X[1]]
new_cat = [round(float(v), 2) for v in ctx[1]]
print("  cat 更新前:", old_cat)
print("  cat 更新后:", new_cat)

head = nn.Linear(D, len(vocab))
logits = head(ctx)
print()
print("=== ④ 线性层 + softmax ===")
print("logits 形状:", tuple(logits.shape), "（3 个位置 x 8 个词）")
print("cat 这一行的 8 个打分:")
for w, s in zip(vocab, logits[1]):
    print("   %-9s %6.2f" % (w, float(s)))

probs = F.softmax(logits[1], dim=0)
print("softmax 后（和 = %.3f）:" % float(probs.sum()))
for w, p in zip(vocab, probs):
    print("   %-9s %.4f" % (w, float(p)))

print()
print("=== ⑤ 交叉熵 ===")
target_word = "sat"
t = w2i[target_word]
p_correct = float(probs[t])
loss = -math.log(p_correct)
print("正确答案是 %r (id=%d)，模型给它 %.4f" % (target_word, t, p_correct))
print("loss = -ln(%.4f) = %.4f" % (p_correct, loss))
print("argmax 预测（推理时取概率最大的词）:", vocab[int(probs.argmax())])
print()
print("对照：F.cross_entropy 的结果 =", round(float(F.cross_entropy(logits[1:2], torch.tensor([t]))), 4))
