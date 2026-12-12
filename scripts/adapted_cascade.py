"""Replay the ExAIS support-size experiment through the frozen offline GPU cascade."""
import argparse
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from risk_funnel.decision.evaluation import answers, policy_probabilities
from risk_funnel.fast import FastModel
from risk_funnel.io import read_json, write_json
from risk_funnel.llm.data import Dataset, as_messages, digest
from risk_funnel.llm.evaluate import cascade
from risk_funnel.llm.feedback import disjoint, transitions
from risk_funnel.llm.robustness import (ROOT, RUN, result_path, routing, score, selected, source_training,
                                        split_info, target_split)
from risk_funnel.llm.validation import external_sms, quality
from risk_funnel.metrics import paired_delta

SIZES = (0, 64, 256)


def prepare(run=RUN, cache=ROOT / ".cache"):
    data = Dataset(run / "data")
    name, model = selected(run, data, "round-selection")
    study = read_json(result_path(run))
    seed = model["recipe"]["seed"]
    source = source_training(run, data, model)
    external, origin = external_sms(cache, data)
    support, calibration, hold = target_split(external, seed)
    disjoint(source, support, calibration, hold)
    expected = {"support": support, "calibration": calibration, "holdout": hold}
    rule = study["fast_routing"]
    if (study["dataset_id"] != data.id or study["seed"] != seed or study["source_training"] != split_info(source)
            or study["expert_bf16"]["artifact_id"] != model["artifact_id"]
            or study["archive_sha256"] != origin["archive_sha256"]
            or any(study["exais"][s] != split_info(rows) for s, rows in expected.items())
            or rule["strategy"] != "nearest_to_0.5" or not 0 <= rule["budget"] <= 1
            or type(rule["window"]) is not int or rule["window"] < 1):
        raise ValueError("Expected the original ExAIS partitions, routing and selected BF16 checkpoint")
    cfg = read_json(run / "config.json" if (run / "config.json").exists() else ROOT / "llm.json")
    settings = dict(dataset_id=data.id, model=name, artifact_id=model["artifact_id"], seed=seed,
                    precision="bf16", archive_sha256=origin["archive_sha256"],
                    holdout_sha256=digest([(r["id"], r["target"], r["sender"]) for r in hold]),
                    batch_size=cfg["eval_batch_size"], **rule)
    arms = {}
    y = np.asarray([r["target"][0] for r in hold])
    for size in SIZES:
        fast = FastModel.fit(as_messages(source + support[:size]), seed)
        scores = score(fast, hold)
        before = policy_probabilities(np.column_stack((1 - scores, scores)), [r["sender"] for r in hold])
        mask, coverage = routing((scores > .5) != y, scores, settings["budget"], settings["window"])
        prior = study["fast_adaptation"][str(size)]["exais_holdout"]
        if (coverage != prior["fast_errors"] or
                any(prior[k] != v for k, v in quality(hold, before).items() if k in ("n", "fp", "fn", "f1"))):
            raise ValueError(f"Fast model diverges from the CPU study at support size {size}")
        arms[str(size)] = (fast, before, mask)
    return data, settings, hold, arms


def replay(rows, before, mask, trace):
    expected = [r["id"] for r, sent in zip(rows, mask, strict=True) if sent]
    if [item["id"] for item in trace] != expected or len(set(expected)) != len(expected):
        raise ValueError("Unexpected, missing or reordered expert IDs")
    after = before.copy()
    if trace:
        try:
            p = np.asarray([item["probabilities"] for item in trace], dtype=float)
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError("Malformed expert probability distributions") from error
        if (p.shape != (len(trace), 5) or not np.all((0 <= p) & (p <= 1))
                or not all(np.allclose(group.sum(1), 1., atol=1e-7, rtol=0) for group in (p[:, :2], p[:, 2:]))):
            raise ValueError("Invalid expert probability distributions")
        after[mask] = p
    return after


def summarize(rows, arms, captures, seed):
    if "0" not in arms or set(captures) != set(arms):
        raise ValueError("Incomplete adaptation arms")
    result = {}
    families = [r["family"] for r in rows]
    y = np.asarray([r["target"][0] for r in rows])
    for arm in sorted(arms, key=int):
        _, before, mask = arms[arm]
        record = captures[arm]
        if not math.isfinite(record["seconds"]) or record["seconds"] <= 0:
            raise ValueError("Expected positive finite timings")
        after = replay(rows, before, mask, record["trace"])
        risk = answers(after)[:, 0]
        if arm == "0":
            reference = risk
        initial = quality(rows, before)
        result[arm] = dict(expert_rows=int(mask.sum()), fast_f1=initial["f1"], fast_joint=initial["joint_accuracy"],
                           cascade=quality(rows, after), changes=transitions(rows, before, after))
        if arm != "0":
            result[arm]["cascade_f1_delta_vs_zero"] = paired_delta(y, risk, reference, families, seed)
    return result


def capture(rows, arms, settings, runtime, sync):
    cfg = dict(window=settings["window"], eval_batch_size=settings["batch_size"])
    records = {}
    for arm, (fast, before, mask) in arms.items():
        actual = np.empty_like(mask)
        sync()
        start = perf_counter()
        temp = runtime.meta["temperatures"]["sms"] if runtime is not None else None
        probs, count = cascade(rows, fast, runtime, temp, cfg, settings["budget"], routed_mask=actual)
        sync()
        seconds = perf_counter() - start
        if (count != mask.sum() or not np.array_equal(actual, mask)
                or not np.allclose(probs[~mask], before[~mask], atol=1e-9, rtol=0)):
            raise ValueError("GPU cascade changed the expected traffic or fast decisions")
        trace = [dict(id=rows[i]["id"], probabilities=probs[i].tolist()) for i in np.flatnonzero(mask)]
        records[arm] = dict(seconds=seconds, trace=trace)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN, help="pipeline directory with completed CPU robustness study")
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--save", action="store_true", help="measure GPU traffic and update the canonical trace")
    mode.add_argument("--verify", action="store_true", help="verify saved IDs, decisions and metrics on CPU")
    args = parser.parse_args()
    run = args.run.resolve()
    trace_path = result_path(run).with_name("adapted-cascade.json")
    data, settings, rows, arms = prepare(run, args.cache)
    if args.save:
        env = dict(device="cpu", timing="single warm end-to-end offline pass per arm")
        runtime, sync = None, lambda: None
        if any(mask.any() for _, _, mask in arms.values()):
            import torch
            from risk_funnel.llm.model import Runtime
            runtime = Runtime(run / settings["model"], settings["precision"])
            if runtime.meta["artifact_id"] != settings["artifact_id"]:
                raise ValueError("The selected checkpoint changed")
            warm = data.rows("validation")[:2]
            for n in (1, 2):
                runtime.scores(warm[:n], settings["batch_size"])
            env.update(device=torch.cuda.get_device_name(runtime.device), cuda=torch.version.cuda,
                       torch=str(torch.__version__), warmup_validation_prefixes=[1, 2])
            sync = torch.cuda.synchronize
        captures = capture(rows, arms, settings, runtime, sync)
        result = dict(settings=settings, environment=env, captures=captures,
                      summary=summarize(rows, arms, captures, settings["seed"]))
        write_json(trace_path, dict(result, trace_id=digest(result)))
    else:
        result = read_json(trace_path)
        if (result.pop("trace_id") != digest(result) or result["settings"] != settings
                or result["summary"] != summarize(rows, arms, result["captures"], settings["seed"])):
            raise ValueError("Saved trace or metrics mismatch")
    for size, summary in result["summary"].items():
        print(size, summary, "seconds", result["captures"][size]["seconds"])


if __name__ == "__main__":
    main()
