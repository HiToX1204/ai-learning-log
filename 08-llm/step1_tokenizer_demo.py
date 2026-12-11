"""W9 动手关 1：让 BPE 自己学出子词（不联网）。

[来源说明] 本文件由 AI 生成、我运行核对，用于教学对照；我自己敲的版本见 my_tokenizer.py。

我们要看两件事：
  1. BPE 从语料里"学"出来的合并规则长什么样
  2. 同一句话，按空格切 vs 按 BPE 切，差别在哪

Run: open in VS Code, click Run.
"""

from tokenizers import Tokenizer, models, trainers, pre_tokenizers

# ---------- 一个很小的语料：故意塞满共享词根/词缀 ----------
corpus = [
    "unbelievable unbelievable believe believable believing",
    "unfortunate unfortunately fortunate fortunately",
    "unhappy unhappy happiness happy happily",
    "learning learn learner learned learning",
    "the cat sat on the mat the cat slept",
]

# ---------- 训练一个 BPE：词表只要 60 个"零件" ----------
tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.Whitespace()

trainer = trainers.BpeTrainer(
    vocab_size=60,
    special_tokens=["[UNK]"],
    show_progress=False,
)

print("=" * 60)
print("1) 让 BPE 从语料里学合并规则")
tok.train_from_iterator(corpus, trainer)

vocab = tok.get_vocab()
print("   学到的零件总数:", len(vocab))
print("   最小的 30 个零件:", sorted(vocab, key=vocab.get)[:30])

# ---------- 对比两种切法 ----------
print()
print("=" * 60)
print("2) 同一个词，按空格切 vs 按 BPE 切")

for word in ["unbelievable", "Unfortunately".lower(), "happiness", "unlearned"]:
    ws = [word]
    bpe = tok.encode(word).tokens
    print("   %-14s 空格切: %-16s BPE 切: %s" % (word, ws, bpe))

# ---------- 整句 ----------
print()
print("=" * 60)
print("3) 整句：id 序列")

sentence = "unhappy learning"
enc = tok.encode(sentence)
print("   原文:", sentence)
print("   tokens:", enc.tokens)
print("   ids   :", enc.ids)
print("   token 数:", len(enc.tokens), " (按空格切是 2 个)")

# ---------- 验证"零件复用" ----------
print()
print("=" * 60)
print("4) 零件复用：不同词共享同一批子词")

for word in ["unhappy", "unfortunate", "unbelievable"]:
    print("   %-14s -> %s" % (word, tok.encode(word).tokens))
