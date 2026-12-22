"""Recompute the extended study decisions from archived evidence on CPU, without saving copies."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from risk_funnel.decision.evaluation import answers
from risk_funnel.decision.data import route_label
from risk_funnel.fast import FastModel
from risk_funnel.io import read_json
from risk_funnel.llm import cost, feedback
from risk_funnel.llm.data import Dataset, as_messages, digest, manifest_for, model_record
from risk_funnel.llm.evaluate import canonical
from risk_funnel.llm.robustness import RUN, result_path, selected, source_training
from risk_funnel.metrics import metrics
from scripts import zero_shot
from scripts.benchmark_cascade import latency


def check(actual, expected, context):
    if actual != expected:
        raise ValueError(f"Audit failed: {context}")


def check_decisions(records, parents, splits):
    check(set(records), set(parents), "candidate coverage")
    for name, record in records.items():
        check(set(record.get("decisions", {})), set(splits), "feedback splits")
        metrics_by_split, changes = {}, {}
        for split, rows in splits.items():
            pred = feedback.decode_decisions(record["decisions"][split], len(rows))
            metrics_by_split[split] = feedback.quality(rows, pred)
            if parents[name] is not None:
                prev = records[parents[name]]["decisions"][split]
                before = feedback.decode_decisions(prev, len(rows))
                changes[split] = feedback.transitions(rows, before, pred)
        check((metrics_by_split, changes), (record["metrics"], record["changes"]), "feedback decisions")


def check_feedback(path, first, data):
    history = read_json(path / "study.json")
    check(history.pop("study_id"), digest(history), "feedback checksum")
    settings, models = history["settings"], history["models"]
    initial = settings["initial"]
    check(settings["dataset_id"], data.id, "feedback dataset")
    check(models[initial]["artifact_id"], first["artifact_id"], "first checkpoint")
    check(settings["artifact_id"], first["artifact_id"], "feedback source")
    check(len(history["rounds"]), settings["rounds"], "feedback rounds")
    current = dict.fromkeys(feedback.ARMS, initial)
    used = {arm: set() for arm in feedback.ARMS}
    parents = {initial: None}

    def rank(key):
        return feedback.rank(models[key]["metrics"])

    for step in history["rounds"]:
        quota = len(step["arms"]["badcase"]["selected"])
        for arm in feedback.ARMS:
            entry = step["arms"][arm]
            parent, child = current[arm], entry["candidate"]
            check(entry["parent"], parent, "feedback parent")
            ids = entry["selected"]
            check(bool(ids), child is not None, "empty feedback")
            if child is not None:
                expected = digest([settings, models[parent]["artifact_id"], ids])[:16]
                check(child, "candidate-" + expected, "feedback selection and model")
                check(parents.setdefault(child, parent), parent, "conflicting feedback parents")
            check(len(set(ids) - used[arm]), len(ids), "repeated feedback")
            used[arm].update(ids)
            if arm in ("random", "uncertainty"):
                check(len(ids), quota, "unmatched controls")
            promote = child is not None and rank(child) < rank(parent)
            check(entry["accepted"], promote, "promotion")
            if promote:
                current[arm] = child
    check(history["incumbents"], current, "incumbents")
    winner = min([initial, *current.values()], key=rank)
    check(history["selected"], winner, "locked feedback winner")
    dev, test = ["validation"], ["test"]
    if first["recipe"]["adapt_comments"]:
        dev.append("video_calibration")
        test.append("video_holdout")
    check_decisions(models, parents, {s: data.rows(s) for s in dev})
    for name, parent in parents.items():
        if parent is not None:
            info = model_record(path / name)
            check((info["artifact_id"], info["parent_artifact"], info["dataset_id"]),
                  (models[name]["artifact_id"], models[parent]["artifact_id"], data.id), "feedback model")
    targets = models if settings["update"] == "head" else {initial, *current.values()}
    check_decisions(history["holdouts"], {k: None if k == initial else initial for k in targets},
                    {s: data.rows(s) for s in test})
    return path / winner, models[winner]["artifact_id"]


def check_cost(path, model, artifact, data, fast, budgets, window, seed):
    doc = read_json(path)
    check((doc["dataset_id"], doc["artifact_id"]), (data.id, artifact), "policy cohort")
    check(doc["policy_id"], digest({k: doc[k] for k in ("dataset_id", "artifact_id", "selected")}), "policy ID")
    policy = doc["selected"]
    scenario = cost.Scenario(**doc["scenario"])
    rows, experts, profiles, hashes, env = cost.development(data, model, doc["profiles"], {"artifact_id": artifact})
    check((profiles, hashes, env), (doc["profiles"], doc["development_scores"], doc["environment"]), "cost profiles")
    scores = fast.scores([r["text"] for r in rows])
    y = np.array([r["target"][0] for r in rows])
    best, grid, count = cost.search(y, scores, experts, profiles, budgets, window, doc["cuts"], scenario)
    check((best["policy"], grid, count), (policy, doc["validation_frontier"], doc["validation_candidates"]),
          "validation optimum")
    recall = doc["recall_priority"]
    public = cost.recall_front(data, seed)
    times = recall["fast_seconds_per_row"]
    check(len(times) == 3 and all(0 < t < float("inf") for t in times), True, "front-end timing")
    estimates = cost.recall_profiles(profiles, float(np.median(times)))
    scores = public.scores([r["text"] for r in rows])
    choice, _, total = cost.search(y, scores, experts, estimates, budgets, window, doc["cuts"], scenario,
                                   recall_priority=True)
    check((choice["policy"], choice["metrics"], total),
          (recall["selected"], recall["validation"], recall["validation_candidates"]), "recall optimum")
    check(recall["policy_id"], digest(dict(dataset_id=data.id, artifact_id=artifact, selected=choice["policy"])),
          "recall selection")
    check_replay(doc, data, fast, model, artifact, profiles, scenario)
    check_replay(recall, data, public, model, artifact, estimates, scenario)
    return policy, recall["selected"], public


def check_replay(doc, data, fast, model, artifact, profiles, scenario):
    policy = doc["selected"]
    rows = data.rows("test")
    scores = fast.scores([r["text"] for r in rows])
    mask = cost.policy_mask(scores, policy)
    precision = policy["precision"]
    if "routed_test" in doc:
        trace = doc["routed_test"]
        check(digest(trace), doc["test_predictions_sha256"], "routed test trace")
        check([t["id"] for t in trace], [rows[i]["id"] for i in np.flatnonzero(mask)], "routed IDs")
        expert = np.zeros(len(rows))
        expert[mask] = [t["spam"] for t in trace]
        check(bool(np.all((expert >= 0) & (expert <= 1))), True, "expert probabilities")
    else:
        suffix = "" if precision == "bf16" else "-" + precision
        archive = model.with_name(model.name + suffix + "-test")
        if suffix and not archive.exists():
            archive = model.parent / (precision + "-test")
        report, _, p = canonical(archive, data, "test")
        check((report["artifact_id"], report["precision"], report["predictions_sha256"]),
              (artifact, precision, doc["test_predictions_sha256"]), "test archive")
        expert = p[:, 1]
    actual = cost.replay(rows, scores, expert, policy, profiles[precision], scenario)
    check(actual, doc["test"], "locked operating point")
    check(doc["acceptance"], "failed" if actual["violated"] else "passed", "acceptance")


def check_http(saved, data, artifact, policy, fast):
    check((saved["dataset_id"], saved["artifact_id"]), (data.id, artifact), "HTTP model")
    rows = data.rows("test")
    check(saved["test_prefix"], len(rows), "HTTP cohort")
    check(any(t["clients"] == 1 for t in saved["results"]), True, "serial replay")
    trials = list(saved["results"]) + (saved["solve_singleton"] or [])
    if "pinned_comparison" in saved:
        pinned = saved["pinned_comparison"]
        peak = max(saved["results"], key=lambda t: t["clients"])
        check((pinned["clients"], pinned["metrics"]["limits"]),
              (peak["clients"], peak["metrics"]["limits"]), "pinned transfer controls")
        check(saved["environment"]["layerwise"] and not saved["environment"]["pinned"], True, "host reference")
        trials.append(pinned)
    if "batch_comparison" in saved:
        batch = saved["batch_comparison"]
        peak = max(saved["results"], key=lambda t: t["clients"])
        check(batch["clients"], peak["clients"], "batching concurrency")
        for name, value in peak["metrics"]["limits"].items():
            if name not in ("batch_size", "wait_ms"):
                check(batch["metrics"]["limits"][name], value, "batching controls")
        trials.append(batch)
    if saved["serial_comparison"]:
        trials.append(saved["serial_comparison"]["eager"])
    for trial in trials:
        trace = trial["trace"]
        check(trial["metrics"]["policy"], policy, "HTTP policy")
        check(sorted(t[0] for t in trace), list(range(len(rows))), "HTTP request IDs")
        scores = fast.scores([rows[t[0]]["text"] for t in trace])
        mask = cost.policy_mask(scores, policy)
        check([t[1] != "fast" for t in trace], mask.tolist(), "HTTP admission")
        check(trial["metrics"]["reserved"], int(mask.sum()), "HTTP counters")
        counts = Counter(t[1] for t in trace)
        check(dict(counts), trial["metrics"]["paths"], "HTTP paths")
        check(latency([t[-1] for t in trace]), trial["latency"], "HTTP latency")
        check({k: latency([t[-1] for t in trace if t[1] == k]) for k in counts},
              trial["by_path"], "HTTP path latency")
        y, predicted, joint = [], [], []
        for i, (idx, route, p, ms) in enumerate(trace):
            if route != "expert" and abs(scores[i] - p) > 1e-9:
                raise ValueError("Wrong fast score")
            check(0 <= p <= 1 and 0 < ms < float("inf"), True, "HTTP observation")
            y.append(rows[idx]["target"][0])
            predicted.append(p >= policy["expert_cut" if route == "expert" else "fast_cut"])
            joint.append(predicted[-1] == y[-1] and
                         route_label(predicted[-1], rows[idx]["sender"]) == rows[idx]["target"][1])
        observed = metrics(y, predicted)
        check(dict(observed, joint_accuracy=float(np.mean(joint))), trial["quality"], "HTTP metrics")


def direct_decisions(record, rows, probs):
    pred = answers(probs)
    changed = record["changed_decisions"]
    indices = {row["id"]: i for i, row in enumerate(rows)}
    for key, pair in changed.items():
        if (key not in indices or not isinstance(pair, list) or len(pair) != 2
                or any(type(x) is not int for x in pair) or pair[0] not in (0, 1) or pair[1] not in (0, 1, 2)
                or pair == pred[indices[key]].tolist()):
            raise ValueError("Invalid HTTP decision delta")
        pred[indices[key]] = pair
    target = np.array([r["target"] for r in rows])
    check(float((pred == target).all(1).mean()), record["joint_accuracy"], "direct joint accuracy")
    check(float((pred[:, 0] == target[:, 0]).mean()), record["risk_accuracy"], "direct risk accuracy")


def check_direct(run, dest, data, names):
    by_model = read_json(dest / "llm-http.json")["dual_graph"]
    for name in names:
        record = by_model[name]
        reference, rows, probs = canonical(run / (name + "-test"), data, "test")
        check((record["dataset_id"], record["artifact_id"], record["batch_predictions_sha256"]),
              (data.id, reference["artifact_id"], reference["predictions_sha256"]), "direct reference")
        samples = record["elapsed_ms"]
        check(len(samples), len(rows), "direct observations")
        check(all(0 < t < float("inf") for t in samples), True, "direct duration")
        for percent in (50, 95, 99):
            check(float(np.percentile(samples, percent)), record[f"p{percent}_ms"], "direct percentile")
        direct_decisions(record, rows, probs)


def check_controls(run, dest, data, first_name, first):
    doc = read_json(dest / "zero-shot.json")
    check((doc["dataset_id"], doc["artifact_id"]), (data.id, first["artifact_id"]), "zero-shot model")
    for split, summary in doc["splits"].items():
        report, rows, probs = canonical(run / (first_name + "-" + split), data, split)
        check(report["predictions_sha256"], summary["reference_predictions_sha256"], "9B reference")
        trace = summary["trace"]
        check([r[0] for r in trace], [r["id"] for r in rows], "zero-shot IDs")
        votes = zero_shot.ballot_predictions(rows, [t[1] for t in trace], [t[2] for t in trace])
        decoded = [zero_shot.parse(t[3], t[4]) for t in trace]
        reference = answers(probs)
        changes = {key: [risk, route] for key, risk, route in summary["decision"]["changed_vs_archived"]}
        decision = [changes.get(row["id"], p) for row, p in zip(rows, reference, strict=True)]
        for name, labels in (("ballot", [v[0] for v in votes]), ("generation", decoded), ("decision", decision)):
            actual = zero_shot.quality(rows, labels, reference)
            check(actual, {k: summary[name][k] for k in actual}, name)
        for size in ("2b", "4b"):
            small = f"governed-{size}" + ("-adapted" if first["recipe"]["adapt_comments"] else "")
            model = model_record(run / small)
            check((model["files"]["training-ids.jsonl"], model["labels_id"]),
                  (first["files"]["training-ids.jsonl"], first["labels_id"]), "matched training data")
            scored, _, p = canonical(run / f"{small}-{split}", data, split)
            check(scored["artifact_id"], model["artifact_id"], "student model")
            joint = float((answers(p) == np.asarray([r["target"] for r in rows])).all(1).mean())
            check(scored["decision"]["joint_accuracy"], joint, "student joint accuracy")
            delta = read_json(run / f"governed-{size}-vs-9b-{split}/comparison.json")
            check(delta["joint_accuracy_delta"], report["decision"]["joint_accuracy"] - joint, "matched delta")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--check-models", action="store_true", help="Also verify the restored student checkpoints")
    args = parser.parse_args()
    run = args.run.resolve()
    data = Dataset(run / "data")
    cfg = read_json(run.parent.parent / "llm.json" if run == RUN else run / "config.json")
    dest = result_path(run).parent
    name, champion = selected(run, data, "round-selection")
    first_name = "governed-9b-adapted" if run == RUN else "round-1"
    first = model_record(run / first_name)
    check_controls(run, dest, data, first_name, first)
    suffix = "-adapted" if first["recipe"]["adapt_comments"] else ""
    check_direct(run, dest, data, [first_name, "governed-2b" + suffix, "governed-4b" + suffix])
    head, head_artifact = check_feedback(run / "feedback-loop", first, data)
    if args.check_models:
        history = read_json(run / "feedback-loop/study.json")
        paths = {run / name, run / ("governed-2b" + suffix), run / ("governed-4b" + suffix)}
        paths.update((run / "feedback-loop" / k).resolve() for k in history["models"])
        for folder in sorted(paths):
            check(manifest_for(folder)["dataset_id"], data.id, "restored model")
        print(f"Verified {len(paths)} restored student checkpoints")
    fast_result = read_json(run / "fast-feedback/selection.json")
    check(fast_result.pop("selection_id"), digest(fast_result), "fast feedback checksum")

    def fast_model(meta):
        return FastModel.fit(as_messages(source_training(run, data, meta)), meta["recipe"]["seed"])

    fast = fast_model(champion)
    artifact = champion["artifact_id"]
    policy, recall, public = check_cost(dest / "policy.json", run / name, artifact, data, fast,
                                        cfg["budgets"], cfg["window"], champion["recipe"]["seed"])
    http = read_json(dest / "cascade-http.json")
    check_http(http, data, artifact, policy, fast)
    check_http(http["recall_priority"][artifact], data, artifact, recall, public)
    if head_artifact != champion["artifact_id"]:
        _, recall, public = check_cost(run / "feedback-loop/policy.json", head, head_artifact, data,
                                       fast_model(first), cfg["budgets"], cfg["window"], first["recipe"]["seed"])
        check_http(http["recall_priority"][head_artifact], data, head_artifact, recall, public)
    print("Verified training cohorts, controls, feedback, policy selection, SMS replay and HTTP admissions")


if __name__ == "__main__":
    main()
