"""Single-GPU execution of frozen Qwen3.5 weights with CPU backing storage."""
from itertools import chain

import torch
from torch import nn


class _HostLinear(nn.Module):
    """A frozen BF16 MLP projection. Gradients still propagate to its GPU input."""
    def __init__(self, linear):
        super().__init__()
        if linear.bias is not None:
            raise ValueError("Host MLP placement expects bias-free Qwen projections")
        self.weight = nn.Parameter(linear.weight.detach().pin_memory(), requires_grad=False)

    def forward(self, x):
        return nn.functional.linear(x, self.weight.to(x.device, non_blocking=True))


class _HostEmbedding(nn.Module):
    def __init__(self, embedding):
        super().__init__()
        self.weight = nn.Parameter(embedding.weight.detach(), requires_grad=False)
        self.padding_idx = embedding.padding_idx

    def forward(self, ids):
        return nn.functional.embedding(ids.cpu(), self.weight, self.padding_idx).to(ids.device)


def place_student(decoder, device):
    """Move trainable projections to CUDA and retain frozen MLPs and vocabulary on CPU."""
    replacements = [(decoder, "embed_tokens", _HostEmbedding(decoder.embed_tokens))]
    for layer in decoder.layers:
        for name in ("gate_proj", "up_proj", "down_proj"):
            projection = getattr(layer.mlp, name)
            replacements.append((layer.mlp, name, _HostLinear(projection)))
    for parent, name, module in replacements:
        setattr(parent, name, None)
    decoder.to(device)
    for parent, name, module in replacements:
        setattr(parent, name, module)
    return decoder


class _LayerInputs(nn.Module):
    """Let the native Qwen prefix prepare the positional arguments and both masks."""
    def forward(self, hidden_states, **kwargs):
        self.hidden = hidden_states
        self.kwargs = kwargs
        return hidden_states


class LayerwiseBallots:
    def __init__(self, model, device):
        self.device = device
        self.body = model.model
        text = self.body.language_model
        self.layers = text.layers
        # Each input is unpadded, text only, and has its own uncached forward.
        # All decoder layers of the same kind receive the same prefix arguments.
        types = list(text.config.layer_types)
        self.first = {kind: types.index(kind) for kind in set(types)}
        self.capture = nn.ModuleList([_LayerInputs() for _ in range(1 + max(self.first.values()))])
        text.layers = self.capture
        text.embed_tokens.to(device)
        text.rotary_emb.to(device)
        self.norm = text.norm.to(device)
        self.head = model.lm_head.to(device)

    @torch.inference_mode()
    def score(self, ballots, rows):
        hidden, contexts = [], []
        for ballot in ballots:
            for row in rows:
                tokens = torch.tensor([ballot.encode(row["text"])], device=self.device)
                self.body(input_ids=tokens, attention_mask=torch.ones_like(tokens), use_cache=False)
                hidden.append(self.capture[0].hidden)
                contexts.append({kind: self.capture[i].kwargs for kind, i in self.first.items()})
        for layer in self.layers:
            weights = {name: tensor.to(self.device)
                       for name, tensor in chain(layer.named_parameters(), layer.named_buffers())}
            for i, context in enumerate(contexts):
                hidden[i] = torch.func.functional_call(layer, weights, (hidden[i],),
                                                       context[layer.layer_type], strict=True)
            del weights
        result = []
        for i, ballot in enumerate(ballots):
            scores = []
            for h in hidden[i * len(rows):(i + 1) * len(rows)]:
                logits = self.head(self.norm(h)[:, -1:, :])
                prob = logits[:, -1, ballot.choices].float().softmax(-1)
                scores.append(prob[0, 0 if ballot.reverse else 1])
            result.append(torch.stack(scores).cpu().tolist())
        return result
