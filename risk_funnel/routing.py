from dataclasses import dataclass
from fractions import Fraction
from time import perf_counter

import numpy as np

from .metrics import metrics


@dataclass(frozen=True)
class Policy:
    fast_cut: float
    expert_cut: float
    window: int
    budget: float
    expert_only: bool = False

    def __post_init__(self):
        if self.window < 1 or not 0 <= self.budget <= 1:
            raise ValueError("window must be positive and budget must be between 0 and 1")


def routed_indices(scores, cut, budget):
    # Exact floor, including the last partial window. Stable ties respect input order.
    limit = int(len(scores) * Fraction(str(budget)))
    return np.argsort(np.abs(scores - cut), kind="stable")[:limit]


def infer(texts, fast, expert, policy):
    """Input is normalized text in arrival order. Only selected rows reach the expert."""
    scores = np.empty(len(texts))
    predicted = np.empty(len(texts), dtype=int)
    routed = np.zeros(len(texts), dtype=bool)
    for start in range(0, len(texts), policy.window):
        block = texts[start:start + policy.window]
        stop = start + len(block)
        if policy.expert_only:
            scores[start:stop] = expert.scores(block)
            predicted[start:stop] = scores[start:stop] >= policy.expert_cut
            routed[start:stop] = True
            continue
        local = fast.scores(block)
        scores[start:stop] = local
        predicted[start:stop] = local >= policy.fast_cut
        indices = routed_indices(local, policy.fast_cut, policy.budget)
        if len(indices):
            rescored = expert.scores([block[i] for i in indices])
            scores[start + indices] = rescored
            predicted[start + indices] = rescored >= policy.expert_cut
            routed[start + indices] = True
    return predicted, routed, scores


def budget_name(budget):
    return f"cap_{100 * budget:g}pct"


def benchmark(rows, warmup, fast, expert, policies, cfg):
    texts, labels = [r.text for r in rows], np.array([r.label for r in rows])
    for policy in policies.values():
        infer(warmup[:policy.window], fast, expert, policy)
    times = {name: [] for name in policies}
    outputs = {}
    rng = np.random.default_rng(cfg["seed"])
    for _ in range(cfg["benchmark_repeats"]):
        for name in rng.permutation(list(policies)):
            start = perf_counter()
            output = infer(texts, fast, expert, policies[name])
            times[name].append((perf_counter() - start) * 1000)
            if name in outputs and not np.array_equal(outputs[name][0], output[0]):
                raise RuntimeError(f"Inconsistent benchmark predictions: {name}")
            outputs[name] = output
    results = {}
    for name, policy in policies.items():
        pred, routed, _ = outputs[name]
        ms_per_1k = float(np.median(times[name])) * 1000 / len(texts)
        results[name] = dict(
            **metrics(labels, pred), fast_items=0 if policy.expert_only else len(texts),
            expert_items=int(routed.sum()), expert_rate=float(routed.mean()),
            direct_ham=int((~routed & (pred == 0)).sum()), direct_spam=int((~routed & (pred == 1)).sum()),
            expert_ham=int((routed & (pred == 0)).sum()), expert_spam=int((routed & (pred == 1)).sum()),
            elapsed_ms=times[name], ms_per_1000=ms_per_1k,
            estimated_cny_per_10000=ms_per_1k * 10 / 3_600_000 * cfg["worker_cny_per_hour"])
    return results, outputs
