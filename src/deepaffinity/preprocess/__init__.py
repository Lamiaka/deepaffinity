"""Offline preprocessing.

common.py   shared steps: load raw -> clean -> filter users       (da-preprocess-common)
train.py    cut at split, select targets (one policy), build vocab, tokenize to shards
                                                                   (da-preprocess-train)
eval.py     cut at split, select targets under a grid of policies, reuse train vocab
                                                                   (da-preprocess-eval)
infer.py    cut at a cutoff, no targets                            (da-preprocess-infer)
"""
