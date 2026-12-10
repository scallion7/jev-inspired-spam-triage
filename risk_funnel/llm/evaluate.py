from statistics import median
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from ..corpus import LABELS
from ..decision.data import PERMUTATIONS, ROUTES, STANDARD
from ..decision.evaluation import (answers, comparison, export_errors, policy_probabilities, prediction_rows,
                                   probabilities, quantization_diff, read_jsonl, summarize, write_jsonl)
from ..decision.revision_data import fingerprint
from ..fast import FastModel
from ..io import read_json, write_json
from ..metrics import metrics
from ..routing import routed_indices
from .data import Dataset, output_directory

TEST_SETS = ("test", "external", "video_holdout")


def evaluation_domain(dataset_id, meta, split):
    if meta["dataset_id"] != dataset_id or split not in TEST_SETS:
        raise ValueError("Evaluation requires a held-out split of the model's dataset")
    if split == "external" and meta["recipe"]["adapt_comments"]:
        raise ValueError("The full external corpus contains adaptation data; use video_holdout for this model")
    return "sms" if split == "test" else "comments"


def context(args):
    from .model import Runtime, manifest_for
    data = Dataset(args.data)
    meta = manifest_for(args.model)
    domain = evaluation_domain(data.id, meta, args.split)
    runtime = Runtime(args.model, args.precision, manifest=meta)
    return data, runtime, data.rows(args.split), meta["temperatures"][domain]


def eval_report(args, cfg):
    with output_directory(args.out) as out:
        data, runtime, rows, temp = context(args)
        y = [r["target"] for r in rows]
        views = []
        orders = (STANDARD, *PERMUTATIONS)
        for index, order in enumerate(orders, start=1):
            views.append(probabilities(runtime.scores(rows, cfg["eval_batch_size"], order), temp))
            print(f"{args.precision} {args.split}: {len(rows)} rows, order {index}/{len(orders)}", flush=True)
        result = summarize(y, views)
        senders = [r["sender"] for r in rows]
        explicit = [policy_probabilities(v[:, :2], senders) for v in views]
        quick = FastModel.load(args.model / "fast").scores([r["text"] for r in rows])
        word = policy_probabilities(np.column_stack((1-quick, quick)), senders)
        preds = list(prediction_rows([SimpleNamespace(id=r["id"]) for r in rows], views))
        write_jsonl(out / "predictions.jsonl", preds)
        export_errors(rows, preds, cfg["high_confidence"], out / "errors.csv")
        write_json(out / "report.json", dict(
            artifact_id=runtime.meta["artifact_id"], dataset_id=data.id, split=args.split, precision=args.precision,
            fp8_layers=runtime.fp8_layers, int4_layers=runtime.int4_layers, predictions_sha256=fingerprint(out / "predictions.jsonl"),
            decision=result, risk_confusion=metrics(np.array(y)[:, 0], answers(views[0])[:, 0]),
            same_risk_with_rule=summarize(y, explicit), word_with_rule=summarize(y, [word])))


def canonical(directory, data, split):
    meta = read_json(directory / "report.json")
    file = directory / "predictions.jsonl"
    if (meta["dataset_id"] != data.id or meta["split"] != split or
            meta["predictions_sha256"] != fingerprint(file)):
        raise ValueError("Comparison requires the same split, dataset and intact predictions")
    rows, preds = data.rows(split), read_jsonl(file)
    comparison(rows, preds)  # Validate IDs, orders, probability mass and semantic keys.
    by_id = {r["id"]: [r["risk"][k] for k in LABELS] + [r["route"][k] for k in ROUTES]
             for r in preds if r["order"] == 0}
    return meta, rows, np.asarray([by_id[r["id"]] for r in rows])


def compare(args, cfg):
    data = Dataset(args.data)
    left, rows, p = canonical(args.left, data, args.split)
    right, _, q = canonical(args.right, data, args.split)
    if left["precision"] != right["precision"] and left["artifact_id"] != right["artifact_id"]:
        raise ValueError("Precision comparisons require the same artifact on both sides")
    y = np.array([r["target"] for r in rows])
    change = quantization_diff(p, q, y)
    change["mean_kl_left_to_right"] = change.pop("mean_kl_fp32_to_int8")
    good_p, good_q = (answers(p) == y).all(1), (answers(q) == y).all(1)
    # Bootstrap paired differences by template family rather than treating near duplicates as independent.
    _, inv = np.unique([r["family"] for r in rows], return_inverse=True)
    size = np.bincount(inv)
    delta = np.bincount(inv, weights=good_q.astype(int) - good_p.astype(int))
    rng = np.random.default_rng(cfg["seed"])
    samples = []
    for _ in range(20):
        indices = rng.integers(len(size), size=(100, len(size)))
        samples.extend(delta[indices].sum(1) / size[indices].sum(1))
    with output_directory(args.out) as out:
        write_json(out / "comparison.json", dict(left=left["artifact_id"], right=right["artifact_id"],
                   precisions=[left["precision"], right["precision"]], dataset_id=data.id, split=args.split,
                   rows=len(y), gained=int((~good_p & good_q).sum()), lost=int((good_p & ~good_q).sum()),
                   joint_delta_95pct_by_family=np.quantile(samples, [.025, .975]).tolist(), **change))


def cascade(rows, fast, runtime, temp, cfg, budget, *, routed_mask=None):
    parts, routed = [], 0
    if routed_mask is not None:
        if routed_mask.shape != (len(rows),) or routed_mask.dtype != np.bool_:
            raise ValueError("Routing trace must be a Boolean array matching the input")
        routed_mask.fill(False)
    for start in range(0, len(rows), cfg["window"]):
        block = rows[start:start + cfg["window"]]
        if budget == 1:
            probs = probabilities(runtime.scores(block, cfg["eval_batch_size"]), temp)
            routed += len(block)
            if routed_mask is not None:
                routed_mask[start:start + len(block)] = True
        else:
            risk = fast.scores([r["text"] for r in block])
            probs = policy_probabilities(np.column_stack((1-risk, risk)), [r["sender"] for r in block])
            idx = routed_indices(risk, .5, budget)
            if len(idx):
                probs[idx] = probabilities(runtime.scores([block[i] for i in idx], cfg["eval_batch_size"]), temp)
                if routed_mask is not None:
                    routed_mask[start + idx] = True
            routed += len(idx)
        parts.append(probs)
    return np.concatenate(parts), routed


def funnel(args, cfg):
    import torch
    with output_directory(args.out) as out:
        data, runtime, rows, temp = context(args)
        device = runtime.device
        fast = FastModel.load(args.model / "fast")
        warm = data.rows("validation")[:cfg["window"]]
        for budget in (0, 1):
            cascade(warm, fast, runtime, temp, cfg, budget)
        rng = np.random.default_rng(cfg["seed"])
        records = {b: [] for b in cfg["budgets"]}
        results = {}
        target = [r["target"] for r in rows]
        for _ in range(cfg["timing_repeats"]):
            for index in rng.permutation(len(records)):
                budget = cfg["budgets"][index]
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                start = perf_counter()
                probs, count = cascade(rows, fast, runtime, temp, cfg, budget)
                torch.cuda.synchronize(device)
                elapsed = perf_counter() - start
                peak = torch.cuda.max_memory_allocated(device)
                records[budget].append(dict(seconds=elapsed, peak_allocated_bytes=peak))
                results[budget] = dict(budget=budget, rows=len(rows), llm_rows=count,
                                       fast_rows=len(rows) if budget < 1 else 0, decision=summarize(target, [probs]))
        for b, runs in records.items():
            seconds = median(r["seconds"] for r in runs)
            results[b].update(runs=runs, messages_per_second=len(rows)/seconds,
                              estimated_cny_per_10000=(seconds/len(rows)*10000/3600*args.cny_per_hour
                                                      if args.cny_per_hour is not None else None))
        # Warm singleton latency includes tokenization, GPU transfer, decision and synchronization.
        runtime.scores(warm[:1], 1)
        times = []
        for row in rows[:args.latency_samples]:
            torch.cuda.synchronize(device)
            start = perf_counter()
            probabilities(runtime.scores([row], 1), temp)
            torch.cuda.synchronize(device)
            times.append(1000 * (perf_counter() - start))
        write_json(out / "funnel.json", dict(dataset_id=data.id, split=args.split, artifact_id=runtime.meta["artifact_id"],
                   precision=args.precision, device=torch.cuda.get_device_name(device), torch=str(torch.__version__),
                   cuda=torch.version.cuda, fp8_layers=runtime.fp8_layers, int4_layers=runtime.int4_layers,
                   host_backed=any(p.device.type == "cpu" for p in runtime.model.backbone.parameters()),
                   cny_per_hour=args.cny_per_hour,
                   window=cfg["window"], batch_size=cfg["eval_batch_size"], warm_single_request_ms=dict(n=len(times),
                   p50=median(times), p95=float(np.quantile(times, .95))), budgets=list(results[b] for b in records)))


def compare_funnels(args):
    files = [folder / "funnel.json" for folder in (args.left, args.right)]
    a, b = map(read_json, files)
    for key in ("artifact_id", "dataset_id", "split", "device", "torch", "cuda",
                "batch_size", "window", "cny_per_hour"):
        if a[key] != b[key]:
            raise ValueError(f"Funnel comparison requires matching {key}")
    if a.get("host_backed") or b.get("host_backed"):
        raise ValueError("Precision cost comparison requires GPU-resident projections")
    quant = b["precision"]
    if a["precision"] != "bf16" or quant not in ("fp8", "int4") or b[f"{quant}_layers"] <= 0:
        raise ValueError("Expected BF16 and a converted checkpoint")
    reference, candidate = [{row["budget"]: row for row in run["budgets"]} for run in (a, b)]
    if reference.keys() != candidate.keys() or not {0, 1} <= reference.keys():
        raise ValueError("Funnel budget grids differ or lack endpoints")
    deltas = []
    for budget in sorted(reference):
        left, right = reference[budget], candidate[budget]
        if (any(left[key] != right[key] for key in ("rows", "llm_rows", "fast_rows"))
                or len(left["runs"]) != len(right["runs"])):
            raise ValueError(f"Unmatched traffic or timing repetitions at budget {budget}")
        seconds_a, seconds_b = [median(r["seconds"] for r in row["runs"]) for row in (left, right)]
        peak_a, peak_b = [max(r["peak_allocated_bytes"] for r in row["runs"]) for row in (left, right)]
        seconds_delta = 10000 * (seconds_b - seconds_a) / left["rows"]
        rate = a["cny_per_hour"]
        deltas.append(dict(budget=budget, joint_accuracy_delta=right["decision"]["joint_accuracy"]
                           - left["decision"]["joint_accuracy"], throughput_ratio=seconds_a / seconds_b,
                           peak_allocated_bytes_delta=peak_b - peak_a, seconds_delta_per_10000=seconds_delta,
                           estimated_cny_delta_per_10000=None if rate is None else seconds_delta * rate / 3600))
    la, lb = (report["warm_single_request_ms"] for report in (a, b))
    if la["n"] != lb["n"]:
        raise ValueError("Unmatched singleton latency sample counts")
    with output_directory(args.out) as out:
        write_json(out / "comparison.json", dict(artifact_id=a["artifact_id"], dataset_id=a["dataset_id"],
                   split=a["split"], precisions=[a["precision"], quant], funnel_sha256=[fingerprint(p) for p in files],
                   latency_delta_ms={key: lb[key] - la[key] for key in ("p50", "p95")}, budgets=deltas))
