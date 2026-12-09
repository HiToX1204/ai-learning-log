from tokenizers import Tokenizer, models, trainers, pre_tokenizers
tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.Whitespace()
print(type(tok))
tok.train_from_iterator(["low lower lowest low"], trainers.BpeTrainer(vocab_size=20, show_progress=False))
print(sorted(tok.get_vocab()))
import json
print(json.loads(tok.to_str())["model"]["merges"])
print(tok.encode("lowers").tokens)
tok.save("08-llm/my_bpe.json")

tok2 = Tokenizer.from_file("08-llm/my_bpe.json")
print(tok2.encode("lowers").tokens)