"""W9 动手关 2：用真实的 GPT-2 分词器（联网，走 hf-mirror）。

[来源说明] 本文件由 AI 生成、我运行核对，用于教学对照；我自己敲的版本见 my_tokenizer_v2.py。

看点：
  1. 英文一句被切成几个 token、id 是多少
  2. GPT-2 是英文语料训练的，中文会被切得很碎 —— 一眼看出"词表决定语言能力"
  3. 同一个词开头带空格的记号 Ġ（代表空格）

Run: open in VS Code, click Run.
"""

import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HOME"] = "D:/deepseek-harness/default-workspace/.hf"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

from tokenizers import Tokenizer

tok = Tokenizer.from_pretrained("gpt2")


def show(text):
    enc = tok.encode(text)
    # GPT-2 用 Ġ 表示"这个词前面有空格"，打印时换成 ␣ 更好看
    pretty = [t.replace("Ġ", "␣") for t in enc.tokens]
    print("  原文 : %s" % text)
    print("  token: %s" % pretty)
    print("  id   : %s" % enc.ids)
    print("  token 数: %d" % len(enc.tokens))
    print()


print("=" * 64)
print("1) 英文句子")
show("I love deep learning")

print("=" * 64)
print("2) 一个词被拆开（词表里没有整词时）")
show("unbelievably")

print("=" * 64)
print("3) 中文：GPT-2 的词表几乎全是英文，中文会被切碎")
show("深度学习很有意思")
show("我爱自然语言处理")

print("=" * 64)
print("4) 同一个意思，中英文 token 数对比")
en = tok.encode("deep learning is interesting")
zh = tok.encode("深度学习很有意思")
print("  英文 %2d 个 token: %s" % (len(en.ids), [t.replace("Ġ", "␣") for t in en.tokens]))
print("  中文 %2d 个 token: %s" % (len(zh.ids), zh.tokens))
print()
print("  结论：同样的意思，中文用了 %.1f 倍的 token" % (len(zh.ids) / len(en.ids)))
