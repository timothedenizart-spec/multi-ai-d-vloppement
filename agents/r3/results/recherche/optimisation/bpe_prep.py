#!/usr/bin/env python3
"""Train a byte-level BPE (vocab 1024) on data3/train.txt and encode both splits.

Writes data3/train.ids.npy (uint16), data3/val.ids.npy, data3/val_off.npy (char
offsets, int32), data3/tokenizer.json. Prints sha256 and chars/token.
"""
import hashlib, json, sys
import numpy as np
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

VOCAB = 1024


def main():
    tr = open("data3/train.txt", encoding="utf-8").read()
    va = open("data3/val.txt", encoding="utf-8").read()
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=VOCAB, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  show_progress=False, special_tokens=[])
    tok.train_from_iterator([tr], trainer=trainer)
    tok.save("data3/tokenizer.json")
    print("vocab size:", tok.get_vocab_size())
    e_tr = tok.encode(tr, add_special_tokens=False)
    e_va = tok.encode(va, add_special_tokens=False)
    ids = np.array(e_tr.ids, dtype=np.uint16)
    vid = np.array(e_va.ids, dtype=np.uint16)
    off = np.array(e_va.offsets, dtype=np.int32)
    np.save("data3/train.ids.npy", ids)
    np.save("data3/val.ids.npy", vid)
    np.save("data3/val_off.npy", off)
    print(f"train: {len(tr)} chars -> {len(ids)} tokens ({len(tr)/len(ids):.3f} chars/token)")
    print(f"val:   {len(va)} chars -> {len(vid)} tokens ({len(va)/len(vid):.3f} chars/token)")
    for f in ("data3/train.ids.npy", "data3/val.ids.npy", "data3/tokenizer.json"):
        b = open(f, "rb").read()
        print(f, len(b), "sha256=" + hashlib.sha256(b).hexdigest())
    print("sample:", repr(tok.decode(vid[:40]))[:160])
    json.dump(dict(vocab=tok.get_vocab_size(), chars_per_token_train=len(tr) / len(ids),
                   chars_per_token_val=len(va) / len(vid), n_train_tokens=int(len(ids)),
                   n_val_tokens=int(len(vid))), open("data3/meta.json", "w"), indent=1)


if __name__ == "__main__":
    main()
