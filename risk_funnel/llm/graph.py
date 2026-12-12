"""Optional BF16 graph replay for single requests to a resident Qwen3.5 text decoder."""
from threading import Lock

import torch

from ..decision.data import STANDARD


def short_delta(query, key, value, g, beta, *, initial_state=None, output_final_state=False,
                use_qk_l2norm_in_kernel=False):
    """Parallel form of the causal gated delta recurrence for short, uncached sequences.

    Write u_i = beta_i (v_i - sum_{j<i} decay_ij (k_i k_j^T) u_j).
    Solving the unit lower triangular system for u avoids a Python loop over
    time steps. The output then uses q_i instead of k_i and includes j=i.
    """
    if initial_state is not None or output_final_state or query.shape[1] > 384:
        raise ValueError("Only uncached short decision sequences support the triangular solve")
    def normalize(x):
        return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)
    if use_qk_l2norm_in_kernel:
        query, key = normalize(query), normalize(key)
    q, k, v = (x.transpose(1, 2).float() for x in (query, key, value))
    weight = beta.transpose(1, 2).float().unsqueeze(-1)
    log_decay = g.transpose(1, 2).float().cumsum(-1)
    # Exponentiate only nonpositive causal differences to avoid overflow.
    decay = (log_decay.unsqueeze(-1) - log_decay.unsqueeze(-2)).tril().exp().tril()
    coefficients = ((k * weight) @ k.transpose(-2, -1)) * decay
    updates = torch.linalg.solve_triangular(coefficients, weight * v, upper=False, unitriangular=True)
    scores = (q * q.shape[-1]**-.5 @ k.transpose(-2, -1)) * decay
    return (scores @ updates).transpose(1, 2).contiguous().to(value.dtype), None


class SingletonGraph:
    """One fixed right-padded sequence, with dynamic token IDs and readout positions."""
    @torch.inference_mode()
    def __init__(self, runtime, example, width=192, solve=False):
        if (runtime.precision != "bf16" or width < 16 or width > 384 or width % 16
                or any(p.device != runtime.device for p in runtime.model.parameters())):
            raise ValueError("Use a GPU-resident BF16 checkpoint and a graph width divisible by 16")
        self.codec, self.width, self.lock = runtime.codec, width, Lock()
        self.count = 0
        device = runtime.device
        self.tokens = torch.full((1, width), self.codec.pad, dtype=torch.long, device=device)
        self.positions = torch.zeros((1, 5), dtype=torch.long, device=device)
        if not self._copy(example, STANDARD):
            raise ValueError("Graph width too small for the warmup sample")
        self.causal = torch.ones(1, 1, width, width, device=device, dtype=torch.bool).tril_()
        # Every score position precedes all padding, so the explicit causal mask is
        # sufficient. Avoid a device -> host bool in the decoder's mask dispatcher.
        decoder = runtime.model.backbone
        if not hasattr(decoder, "_update_linear_attn_mask"):
            raise RuntimeError("Unsupported text decoder")
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream())
        originals = [(m, m.chunk_gated_delta_rule) for m in decoder.modules()
                     if solve and hasattr(m, "chunk_gated_delta_rule")]
        if solve and not originals:
            raise ValueError("No compatible linear attention layers")
        for layer, _ in originals:
            layer.chunk_gated_delta_rule = short_delta
        decoder._update_linear_attn_mask = lambda *args, **kwargs: None
        try:
            with torch.cuda.stream(stream), torch.device(device):
                for _ in range(3):
                    runtime.model(self.tokens, self.causal, self.positions)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=stream):
                    self.output = runtime.model(self.tokens, self.causal, self.positions)
        finally:
            del decoder._update_linear_attn_mask
            for layer, original in originals:
                layer.chunk_gated_delta_rule = original
        torch.cuda.current_stream().wait_stream(stream)
        ordinary = runtime.scores([example], 1)[0]
        actual = self.score(example, STANDARD)[0]
        for sl in (slice(2), slice(2, None)):
            if ordinary[sl].argmax() != actual[sl].argmax():
                raise ValueError("Graph warmup changed a decision")
        self.count = 0

    def _copy(self, row, order):
        ids, ends = self.codec.encode(row, order)
        if len(ids) > self.width:
            return False
        self.tokens.copy_(torch.tensor([ids + [self.codec.pad] * (self.width - len(ids))], device="cpu"))
        self.positions.copy_(torch.tensor([ends], device="cpu"))
        return True

    @torch.inference_mode()
    def score(self, row, order):
        with self.lock:
            if not self._copy(row, order):
                return None
            self.graph.replay()
            output = self.output.cpu()
            if not torch.isfinite(output).all().item():
                raise FloatingPointError("Nonfinite graph logits")
            self.count += 1
            return output.double().numpy()
