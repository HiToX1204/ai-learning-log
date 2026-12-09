import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HOME"] = "D:/deepseek-harness/default-workspace/.hf"

from tokenizers import Tokenizer
mine = Tokenizer.from_file("08-llm/my_bpe.json")
gpt2 = Tokenizer.from_pretrained("gpt2")

print("我的:", mine.encode("unhappy learning").tokens)
print("GPT2:", gpt2.encode("unhappy learning").tokens)
print(mine.decode(mine.encode("unhappy learning").ids))
print(mine.decode(mine.encode("lowers").ids))