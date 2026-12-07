import copy
import itertools
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn.functional import cross_entropy
from transformers import BertForMaskedLM, BertTokenizerFast

from .data import OPTIONS, SENDERS, state, targets


ORDERS = tuple(itertools.product(itertools.permutations((0, 1)), itertools.permutations((2, 3, 4))))


class Codec:
    def __init__(self, vocab: Path, text_tokens, *, risk_only=False):
        self.tokenizer = BertTokenizerFast(vocab_file=str(vocab), do_lower_case=True)
        self.text_tokens = text_tokens
        self.risk_only = risk_only
        self.orders = (((0, 1),), ((1, 0),)) if risk_only else ORDERS
        tok = self.tokenizer
        tokens = lambda s: tok.encode(s, add_special_tokens=False)
        self.prefix = {s: [tok.cls_token_id, *tokens("message:" if risk_only else f"sender is {s}. message:")]
                       for s in SENDERS}
        choices = [tokens(f"{name}: {criterion}. applies:") + [tok.mask_token_id]
                   for name, criterion in (OPTIONS[:2] if risk_only else OPTIONS)]
        self.suffix = {}
        for order in self.orders:
            suffix, positions = [tok.sep_token_id], [0] * len(choices)
            for question, indices in zip(("message risk?", "delivery action?"), order):
                suffix.extend(tokens(question))
                for index in indices:
                    suffix.extend(choices[index])
                    positions[index] = len(suffix) - 1
                suffix.append(tok.sep_token_id)
            self.suffix[order] = suffix, positions

    def tokenize(self, states):
        return self.tokenizer([s.text for s in states], add_special_tokens=False, truncation=True,
                              max_length=self.text_tokens)["input_ids"]

    def pack(self, states, word_ids, orders):
        sequences, locations = [], []
        for s, words, order in zip(states, word_ids, orders):
            prefix = self.prefix[s.sender] + words
            suffix, positions = self.suffix[order]
            sequences.append(prefix + suffix)
            locations.append([p + len(prefix) for p in positions])
        width = max(map(len, sequences))
        ids = torch.tensor([seq + [0] * (width - len(seq)) for seq in sequences], dtype=torch.long)
        return ids, ids.ne(0).long(), torch.tensor(locations, dtype=torch.long)

    def encode(self, states, order=None):
        if order is None:
            order = self.orders[0]
        return self.pack(states, self.tokenize(states), [order] * len(states))


class LowRank(nn.Module):
    def __init__(self, linear, rank):
        super().__init__()
        self.base = linear
        self.down = nn.Linear(linear.in_features, rank, bias=False)
        self.up = nn.Linear(rank, linear.out_features, bias=False)
        self.scale = 2.
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x)) * self.scale

    def merged(self):
        layer = copy.deepcopy(self.base)
        with torch.no_grad():
            layer.weight.add_(self.up.weight @ self.down.weight, alpha=self.scale)
        return layer


class DecisionModel(nn.Module):
    def __init__(self, checkpoint, codec, depth, rank):
        super().__init__()
        pretrained, info = BertForMaskedLM.from_pretrained(checkpoint, local_files_only=True, weights_only=True,
            use_safetensors=(checkpoint / "model.safetensors").is_file(), attn_implementation="eager", output_loading_info=True)
        if any(not k.endswith(("position_ids", "token_type_ids")) for k in info["missing_keys"]):
            raise ValueError(f"Incomplete masked-LM checkpoint: {info['missing_keys']}")
        self.encoder = pretrained.bert
        if not 1 <= depth <= len(self.encoder.encoder.layer):
            raise ValueError("Depth exceeds the pretrained encoder")
        self.encoder.encoder.layer = self.encoder.encoder.layer[:depth]
        self.encoder.requires_grad_(False)
        # The base readout scores the pretrained MLM's 'yes' vs 'no' at each criterion.
        mlm = pretrained.cls.predictions
        self.transform = mlm.transform
        self.readout = nn.Linear(self.encoder.config.hidden_size, 1)
        yes, no = codec.tokenizer.convert_tokens_to_ids(["yes", "no"])
        if yes == no or codec.tokenizer.unk_token_id in (yes, no):
            raise ValueError("Checkpoint vocabulary needs yes/no tokens")
        with torch.no_grad():
            self.readout.weight.copy_(mlm.decoder.weight[yes] - mlm.decoder.weight[no])
            self.readout.bias.copy_(mlm.bias[yes] - mlm.bias[no])
        for layer in self.encoder.encoder.layer:
            attention = layer.attention.self
            attention.query = LowRank(attention.query, rank)
            attention.value = LowRank(attention.value, rank)

    def forward(self, ids, mask, positions):
        hidden = self.encoder(input_ids=ids, attention_mask=mask, return_dict=False)[0]
        selected = hidden.gather(1, positions.unsqueeze(-1).expand(-1, -1, hidden.shape[-1]))
        return self.readout(self.transform(selected)).squeeze(-1)

    def merged(self):
        net = copy.deepcopy(self).eval()
        for layer in net.encoder.encoder.layer:
            att = layer.attention.self
            att.query, att.value = att.query.merged(), att.value.merged()
        return net

    def save_adapter(self, path):
        trainable = {k:p.detach().cpu().contiguous() for k,p in self.named_parameters() if p.requires_grad}
        save_file(trainable, str(path))

    def load_adapter(self, path):
        weights = load_file(str(path))
        expected = {k for k,p in self.named_parameters() if p.requires_grad}
        if weights.keys() != expected:
            raise ValueError("Adapter parameter names differ from the declared architecture")
        self.load_state_dict(weights, strict=False)
        return self.eval()


@torch.inference_mode()
def logits(model, codec, states, batch_size, order=None):
    model.eval()
    values = [model(*codec.encode(states[i:i+batch_size], order)).detach().numpy()
              for i in range(0, len(states), batch_size)]
    return np.concatenate(values).astype(float)


def train(rows, checkpoint, codec, depth, cfg):
    start_time = perf_counter()
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    net = DecisionModel(checkpoint, codec, depth, cfg["lora_rank"])
    states = [state(r) for r in rows]
    word_ids = codec.tokenize(states)
    labels = torch.tensor([[r.label] for r in rows] if codec.risk_only else targets(rows), dtype=torch.long)
    weights = []
    for j, classes in enumerate((2,) if codec.risk_only else (2, 3)):
        count = torch.bincount(labels[:, j], minlength=classes).clamp(min=1)
        weights.append((len(rows) / count.float()).sqrt())
    params = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=.01)
    history = []
    for epoch in range(cfg["epochs"]):
        net.train()
        total_loss = 0.
        shuffled = rng.permutation(len(rows))
        for start in range(0, len(rows), cfg["batch"]):
            ix = shuffled[start:start+cfg["batch"]]
            orders = [codec.orders[i] for i in rng.integers(len(codec.orders), size=len(ix))]
            batch = codec.pack([states[i] for i in ix], [word_ids[i] for i in ix], orders)
            scores = net(*batch)
            loss = cross_entropy(scores[:, :2], labels[ix, 0], weight=weights[0])
            if not codec.risk_only:
                loss = (loss + cross_entropy(scores[:, 2:], labels[ix, 1], weight=weights[1])) / 2
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.)
            optimizer.step()
            total_loss += float(loss.detach()) * len(ix)
        history.append(total_loss / len(rows))
        print(f"Structured decision {depth}L epoch {epoch+1}: loss {history[-1]:.4f}", flush=True)
    stats = dict(layers=depth, hidden=net.encoder.config.hidden_size, train_seconds=perf_counter()-start_time,
                 rank=cfg["lora_rank"], rows=len(rows), loss=history,
                 trainable=sum(p.numel() for p in params), total=sum(p.numel() for p in net.parameters()))
    return net.eval(), stats
