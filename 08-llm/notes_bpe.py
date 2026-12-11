import glob

lines = []
for p in glob.glob("notes/*.md") + glob.glob("logs/*.md") + glob.glob("topics/*.md"):
    for ln in open(p, encoding="utf-8"):
        ln = ln.strip()
        if len(ln) > 10:
            lines.append(ln)
print("语料行数:", len(lines))
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()
tok.train_from_iterator(
    lines,
    trainers.BpeTrainer(vocab_size=800, show_progress=False,
                        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()),
)
tok.save("08-llm/notes_bpe.json")
print("零件数:", len(tok.get_vocab()))
small = Tokenizer.from_file("08-llm/v2.json")

for s in ["unhappy learning", "深度学习", "损失函数是交叉熵", "the model learns from data"]:
    print("%-24s 字符%d  小语料%d  笔记语料%d" % (
        s, len(s), len(small.encode(s).ids), len(tok.encode(s).ids)))