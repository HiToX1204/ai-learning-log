from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, processors

tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()

tok.train_from_iterator(
    ["low lower lowest low"],
    trainers.BpeTrainer(vocab_size=300, show_progress=False,
                        special_tokens=["[CLS]", "[SEP]"],
                        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()),
)

tok.post_processor = processors.TemplateProcessing(
    single="[CLS] $A [SEP]",
    special_tokens=[("[CLS]", tok.token_to_id("[CLS]")),
                    ("[SEP]", tok.token_to_id("[SEP]"))],
)

e = tok.encode("low lower")
print("tokens:", e.tokens)
print("ids   :", e.ids)
print("decode:", repr(tok.decode(e.ids)))