"""All criteria precede the five readouts so a causal language model can see the entire decision."""
from functools import lru_cache
from itertools import permutations, product

from ..decision.data import OPTIONS, SENDERS, STANDARD

PROMPT_VERSION = "jev-sms-en-v1"
ALL_ORDERS = tuple(product(permutations(STANDARD[0]), permutations(STANDARD[1])))


def clipped(ids, limit):
    if limit < 1:
        raise ValueError("max_tokens leaves no space for the message and the complete decision schema")
    if len(ids) <= limit:
        return ids
    left = (limit + 1) // 2
    return ids[:left] + (ids[-(limit - left):] if limit > left else [])


class Codec:
    def __init__(self, tokenizer, max_tokens):
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        self.pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        if self.pad is None:
            raise ValueError("Tokenizer needs a pad or EOS token")

    @lru_cache(maxsize=128)
    def schema(self, sender, order):
        if sender not in SENDERS:
            raise ValueError("Unknown sender relationship")
        encode = self.tokenizer.encode
        prefix = encode(f"Classify this message. Sender relationship: {sender}.\nMessage:\n",
                        add_special_tokens=False)
        criteria = "\nDecision criteria:\n" + "\n".join(
            f"{question} / {OPTIONS[i][0]}: {OPTIONS[i][1]}"
            for question, group in zip(("Risk", "Action"), order) for i in group)
        suffix = encode(criteria + "\nEvaluate each candidate.", add_special_tokens=False)
        ends = [0] * len(OPTIONS)
        for question, group in zip(("Risk", "Action"), order):
            for i in group:
                suffix.extend(encode(f"\n{question} [{OPTIONS[i][0]}] score:", add_special_tokens=False))
                ends[i] = len(suffix) - 1
        return prefix, suffix, ends

    def encode(self, row, order):
        prefix, suffix, ends = self.schema(row["sender"], order)
        text = self.tokenizer.encode(row["text"], add_special_tokens=False, split_special_tokens=True)
        message = clipped(text, self.max_tokens - len(prefix) - len(suffix))
        offset = len(prefix) + len(message)
        return prefix + message + suffix, [offset + i for i in ends]

    def batch(self, rows, orders, device):
        import torch
        encoded = [self.encode(row, order) for row, order in zip(rows, orders, strict=True)]
        length = max(len(ids) for ids, _ in encoded)
        # Padded time dimension is a multiple of 16 for the optional FP8 GEMMs.
        length = (length + 15) // 16 * 16
        tokens, masks, positions = [], [], []
        for ids, ends in encoded:
            n = len(ids)
            tokens.append(ids + [self.pad] * (length - n))
            masks.append([1] * n + [0] * (length - n))
            positions.append(ends)
        return tuple(torch.tensor(x, dtype=torch.long, device=device) for x in (tokens, masks, positions))
