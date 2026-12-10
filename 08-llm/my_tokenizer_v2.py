from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()

tok.train_from_iterator(
    ["low lower lowest low"],
    trainers.BpeTrainer(vocab_size=300, show_progress=False,
                        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()),
)
    
for s in ["unhappy learning", "lowers", "深度学习"]:
    e = tok.encode(s)
    print("%-18s tokens=%s" % (s, e.tokens[:8]))
    print("%-18s decode=%r" % ("", tok.decode(e.ids)))