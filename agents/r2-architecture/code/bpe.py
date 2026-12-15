"""Train a BPE-1024 tokenizer on the 3 M corpus and write token ids + a char count per split.

bpc must stay bits per CHARACTER, so we also record the exact character count of each
tokenized split; the evaluation divides total nats by that count.
"""
import json
import os

import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "..", "build")
VOCAB = 1024


def main():
    tr = open(os.path.join(BUILD, "train3m.txt")).read()
    va = open(os.path.join(BUILD, "val3m.txt")).read()

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=VOCAB, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  special_tokens=[], show_progress=False)
    # train on line-chunks to keep memory low
    tok.train_from_iterator([tr[i:i + 200_000] for i in range(0, len(tr), 200_000)], trainer=trainer)
    tok.save(os.path.join(BUILD, "bpe1024.json"))

    for name, text in (("train", tr), ("val", va)):
        ids = []
        for i in range(0, len(text), 200_000):
            ids.extend(tok.encode(text[i:i + 200_000]).ids)
        arr = np.array(ids, dtype=np.uint16)
        arr.tofile(os.path.join(BUILD, f"{name}_bpe.bin"))
        info = dict(tokens=int(arr.size), chars=len(text),
                    chars_per_token=len(text) / arr.size, vocab=int(max(ids)) + 1)
        json.dump(info, open(os.path.join(BUILD, f"{name}_bpe_info.json"), "w"), indent=1)
        print(name, info)


if __name__ == "__main__":
    main()
