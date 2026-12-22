"""Select an SMS cascade on development traffic, then replay its frozen policy."""
import argparse
from dataclasses import asdict, dataclass
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from ..decision.data import route_label
from ..decision.revision_data import fingerprint
from ..fast import FastModel
from ..io import read_json, write_json
from ..metrics import metrics
from .__main__ import config
from .data import Dataset, as_messages, digest, model_record
from .evaluate import canonical
from .traffic import routed_mask, validation_radius


@dataclass(frozen=True)
class Scenario:
    cny_per_hour: float = 4.
    fp_cny: float = .01
    fn_cny: float = .05
    max_budget: float = .20
    max_fpr: float = .03
    min_recall: float = .95
    min_precision: float = .80
    max_gib: float = 24.

    def __post_init__(self):
        if (not all(math.isfinite(v) and v >= 0 for v in asdict(self).values())
                or max(self.max_budget, self.max_fpr, self.min_recall, self.min_precision) > 1):
            raise ValueError("Expected finite nonnegative prices and valid rate constraints")


def assess(targets, fast, expert, mask, policy, profile, scenario):
    pred = np.where(mask, expert >= policy["expert_cut"], fast >= policy["fast_cut"])
    m = metrics(targets, pred)
    n, calls = len(pred), int(mask.sum())
    fpr = m["fp"] / (m["tn"] + m["fp"])
    seconds = profile["fast_per_row"] * n + profile["expert_per_row"] * calls
    inference = scenario.cny_per_hour * seconds / 3600
    loss = m["fp"] * scenario.fp_cny + m["fn"] * scenario.fn_cny
    peak = profile["warm_gib"] if policy["budget"] else 0.
    checks = dict(budget=policy["budget"] <= scenario.max_budget, recall=m["recall"] >= scenario.min_recall,
                  precision=m["precision"] >= scenario.min_precision, fpr=fpr <= scenario.max_fpr,
                  memory=peak <= scenario.max_gib)
    return dict(**m, calls=calls, call_rate=calls/n, fpr=fpr, warm_gib=peak,
                estimate_seconds_per_10k=seconds*10000/n, inference_cny_per_10k=inference*10000/n,
                error_cny_per_10k=loss*10000/n, total_cny_per_10k=(loss+inference)*10000/n,
                violated=[k for k, ok in checks.items() if not ok])


def rank(row):
    rule, result = row["policy"], row["metrics"]
    return (result["total_cny_per_10k"], result["calls"], rule["budget"],
            abs(rule["fast_cut"] - .5) + abs(rule["expert_cut"] - .5), rule["precision"])


def recall_front(data, seed):
    """The recall experiment uses public labels from the SMS training split only."""
    return FastModel.fit(as_messages(data.rows("train")), seed)


def recall_profiles(profiles, seconds):
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Invalid front-end timing")
    return {k: dict(v, fast_per_row=seconds) for k, v in profiles.items()}


def bands(fast, budget, cuts, recall_priority):
    if not recall_priority:
        for cut in cuts:
            yield cut, validation_radius(fast, budget, cut), (cut,)
    else:
        # Route ambiguous scores around 0.5 independently of the fast decision.
        for radius in ([float(budget)] if budget in (0, 1) else [i/20 for i in range(1, 10)]):
            yield .5, radius, cuts


def policy_mask(scores, policy):
    center = .5 if policy.get("recall_priority") else policy["fast_cut"]
    return routed_mask(scores, policy["budget"], center, policy["radius"], policy["window"])


def search(y, fast, experts, profiles, budgets, window, cuts, scenario, *, recall_priority=False):
    if (set(y) != {0, 1} or not experts or len(y) != len(fast)
            or not all(len(p) == len(y) and np.all((0 <= p) & (p <= 1)) for p in experts.values())
            or not cuts or not all(0 < t < 1 for t in cuts)):
        raise ValueError("Need both risk classes, valid thresholds and aligned expert scores")
    objective = (lambda r: (r["metrics"]["fn"], rank(r))) if recall_priority else rank
    frontier, count = [], 0
    for budget in budgets:
        for precision, expert in experts.items():
            rows = []
            for center, radius, thresholds in bands(fast, budget, cuts, recall_priority):
                mask = routed_mask(fast, budget, center, radius, window)
                for fc in thresholds:
                    for ec in cuts if budget else [.5]:
                        policy = dict(precision=precision, budget=budget, window=window,
                                      fast_cut=fc, expert_cut=ec, radius=radius)
                        if recall_priority:
                            policy["recall_priority"] = True
                        values = assess(y, fast, expert, mask, policy, profiles[precision], scenario)
                        rows.append(dict(policy=policy, metrics=values))
            count += len(rows)
            # Show the optimum for each precision and allowance, retaining infeasible
            # groups for diagnosis, but never admitting them to the operating point.
            feasible = [r for r in rows if not r["metrics"]["violated"]]
            frontier.append(dict(feasible_count=len(feasible), **min(feasible or rows, key=objective)))
    accepted = [r for r in frontier if r["feasible_count"]]
    if not accepted:
        raise ValueError("No validation policy satisfies all constraints. No holdout was opened.")
    return min(accepted, key=objective), frontier, count


def development(data, model, precisions, meta):
    scores, profiles, signatures = {}, {}, {}
    directory = model.with_name(model.name + "-validation")
    rows = data.rows("validation")
    context, front_samples = None, []
    for precision in precisions:
        saved = read_json(directory / f"scores-{precision}.json")
        signatures[precision] = saved.pop("scores_id")
        sample = saved["validation"]
        environment = {k: saved[k] for k in ("device", "uuid", "torch", "cuda", "batch_size")}
        if (signatures[precision] != digest(saved) or saved["dataset_id"] != data.id
                or saved["artifact_id"] != meta["artifact_id"] or precision != saved["precision"]
                or sample["ids"] != [r["id"] for r in rows] or (context and context != environment)
                or not all(math.isfinite(sample[k]) and sample[k] > 0
                           for k in ("fast_seconds", "expert_seconds", "peak_bytes"))):
            raise ValueError("Mismatched or damaged development scores")
        context = environment
        front_samples.append(sample["fast_seconds"])
        scores[precision] = np.asarray(sample["spam"])
        profiles[precision] = dict(expert_per_row=sample["expert_seconds"]/len(rows),
                                   warm_gib=sample["peak_bytes"]/2**30)
    # The identical CPU front end is shared, including when the budget is 100%.
    front = np.median(front_samples) / len(rows)
    for profile in profiles.values():
        profile["fast_per_row"] = float(front)
    return rows, scores, profiles, signatures, context


def replay(rows, fast, expert, policy, profile, scenario):
    y = np.array([r["target"][0] for r in rows])
    mask = policy_mask(fast, policy)
    report = assess(y, fast, expert, mask, policy, profile, scenario)
    initial = fast >= policy["fast_cut"]
    pred = np.where(mask, expert >= policy["expert_cut"], initial)
    routes = np.array([route_label(p, r["sender"]) for p, r in zip(pred, rows, strict=True)])
    if not all(route_label(r["target"][0], r["sender"]) == r["target"][1] for r in rows):
        raise ValueError("Different routing reference policy")
    report.update(fast_errors=int((initial != y).sum()), fixed=int(((initial != y) & (pred == y)).sum()),
                  introduced=int(((initial == y) & (pred != y)).sum()),
                  missed_on_fast=int(((initial != y) & ~mask).sum()),
                  wrong_deliver=int(((routes == 0) & (y == 1)).sum()),
                  wrong_quarantine=int(((routes == 2) & (np.array([r["target"][1] for r in rows]) != 2)).sum()),
                  route_counts=np.bincount(routes, minlength=3).tolist())
    return report


def select_recall(data, meta, rows, experts, profiles, cfg, cuts, scenario):
    fast = recall_front(data, meta["recipe"]["seed"])
    texts = [r["text"] for r in rows]
    scores = fast.scores(texts)
    times = []
    for _ in range(3):
        start = perf_counter()
        for text in texts:
            fast.scores([text])
        times.append((perf_counter() - start) / len(texts))
    estimates = recall_profiles(profiles, float(np.median(times)))
    y = np.array([r["target"][0] for r in rows])
    best, _, count = search(y, scores, experts, estimates, cfg["budgets"], cfg["window"], cuts,
                            scenario, recall_priority=True)
    policy = best["policy"]
    key = dict(dataset_id=data.id, artifact_id=meta["artifact_id"], selected=policy)
    return fast, estimates, dict(selected=policy, policy_id=digest(key), fast_seconds_per_row=times,
                                 validation_candidates=count, validation=best["metrics"])


def run(args):
    data, meta = Dataset(args.data), model_record(args.model)
    if data.id != meta["dataset_id"]:
        raise ValueError("Checkpoint does not match this dataset")
    for filename in ("fast/vocabulary.json", "fast/weights.npz"):
        if fingerprint(args.model / filename) != meta["files"][filename]:
            raise ValueError("Fast classifier fingerprint mismatch")
    fast = FastModel.load(args.model / "fast")
    cfg = config(args.config)
    scenario = Scenario(**{k: getattr(args, k) for k in asdict(Scenario())})
    rows, experts, profiles, signatures, env = development(data, args.model, args.precision, meta)
    scores = fast.scores([r["text"] for r in rows])
    y = np.array([r["target"][0] for r in rows])
    best, frontier, count = search(y, scores, experts, profiles, cfg["budgets"], cfg["window"],
                                   args.cuts, scenario)
    recall = None
    if getattr(args, "with_recall", False):
        recall = select_recall(data, meta, rows, experts, profiles, cfg, args.cuts, scenario)
        print("Recall validation", recall[2])
    if args.validation_only:
        print("Validation", best)
        return
    policy = best["policy"]
    result = dict(dataset_id=data.id, artifact_id=meta["artifact_id"], selected=policy)
    result["policy_id"] = digest(result)
    result.update(scenario=asdict(scenario), cuts=args.cuts, development_scores=signatures,
                  time_model="warm validation wall time per singleton CPU + per row of batched expert, linear estimate",
                  validation_candidates=count, validation_frontier=frontier, environment=env, profiles=profiles)
    # Both policies are frozen before either holdout is accessed.
    confirm(args, data, meta, fast, result, profiles, scenario, env, args.infer_routed)
    if recall:
        front, estimates, experiment = recall
        confirm(args, data, meta, front, experiment, estimates, scenario, env, True)
        result["recall_priority"] = experiment
        print("Recall SMS test", experiment["test"])
    result["memory_scope"] = "warm allocated GiB only, excludes load and conversion"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print("Validation", best, "\nLocked SMS test", result["test"])


def confirm(args, data, meta, fast, result, profiles, scenario, env, infer_routed):
    policy = result["selected"]
    precision = policy["precision"]
    suffix = "" if precision == "bf16" else "-" + precision
    archive = args.model.with_name(args.model.name + suffix + "-test")
    if suffix and not archive.exists():
        archive = args.model.parent / (precision + "-test")
    if infer_routed:
        rows = data.rows("test")
        scores = fast.scores([r["text"] for r in rows])
        idx = np.flatnonzero(policy_mask(scores, policy))
        expert = np.zeros(len(rows))
        if len(idx):
            from .model import Runtime
            from ..decision.evaluation import probabilities
            runtime = Runtime(args.model, precision)
            z = runtime.scores([rows[j] for j in idx], env["batch_size"])
            expert[idx] = probabilities(z, meta["temperatures"]["sms"])[:, 1]
        result["routed_test"] = [{"id": rows[j]["id"], "spam": expert[j]} for j in idx]
        result["test_predictions_sha256"] = digest(result["routed_test"])
    else:
        reference, rows, probs = canonical(archive, data, "test")
        if reference["artifact_id"] != meta["artifact_id"] or reference["precision"] != precision:
            raise ValueError("Wrong expert predictions for this policy")
        scores = fast.scores([r["text"] for r in rows])
        expert = probs[:, 1]
        result["test_predictions_sha256"] = reference["predictions_sha256"]
    result["test"] = replay(rows, scores, expert, policy, profiles[precision], scenario)
    result["acceptance"] = "failed" if result["test"]["violated"] else "passed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "model"):
        parser.add_argument("--" + name, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path, help="Save a frozen policy and evaluate the locked test set")
    mode.add_argument("--validation-only", action="store_true",
                      help="Explore a price or constraint without opening holdouts or saving a policy")
    parser.add_argument("--config", type=Path, default=Path("llm.json"))
    parser.add_argument("--with-recall", action="store_true",
                        help="Also lock an SMS-only front end with recall ahead of cost and score its routed rows")
    parser.add_argument("--infer-routed", action="store_true",
                        help="Run only the locked holdout calls when no full prediction archive is available")
    parser.add_argument("--precision", nargs="+", choices=("bf16", "int4", "fp8"), default=["bf16", "int4"])
    parser.add_argument("--cuts", nargs="+", type=float, default=[i/20 for i in range(2, 20)])
    for name, value in asdict(Scenario()).items():
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=value)
    args = parser.parse_args()
    if args.infer_routed and args.validation_only:
        parser.error("--infer-routed requires --out")
    run(args)


if __name__ == "__main__":
    main()
