"""Audit GPU 2 HTTP decisions, development budgets and the independent SMS routing study."""
import argparse
import gc
import http.client
import json
from pathlib import Path
from threading import Thread
from time import perf_counter

import numpy as np
import torch

from risk_funnel.corpus import LABELS
from risk_funnel.decision.data import ROUTES, VERSION
from risk_funnel.decision.deployment import latency_stats
from risk_funnel.decision.evaluation import answers, policy_probabilities, read_jsonl
from risk_funnel.decision.http_service import server
from risk_funnel.decision.revision_data import fingerprint
from risk_funnel.fast import FastModel
from risk_funnel.io import read_json, write_json
from risk_funnel.llm.__main__ import config
from risk_funnel.llm.data import Dataset, model_record
from risk_funnel.llm.evaluate import canonical, cascade
from risk_funnel.llm.model import Runtime, manifest_for
from risk_funnel.llm.validation import choose_budget, external_sms, quality
from risk_funnel.routing import routed_indices

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/gpu2"
CONTROLS = ("public-2b", "public-4b", "public-9b")
N = 100
WARMUP = 10


def request(port, row, precision):
    packet = json.dumps(dict(text=row["text"], sender=row["sender"], domain="sms")).encode()
    start = perf_counter()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        conn.request("POST", "/decide", packet, {"Content-Type": "application/json"})
        response = conn.getresponse()
        body = json.loads(response.read())
    finally:
        conn.close()
    ms = (perf_counter() - start) * 1000
    if (response.status != 200 or body["policy_version"] != VERSION or
            body["precision"] != precision or body["sender"] != row["sender"]):
        raise ValueError(f"Serving metadata mismatch for {row['id']}")
    labels = []
    for key, names in (("risk", LABELS), ("route", ROUTES)):
        scores = body[key]
        if (set(scores) != set(names) or not all(0 <= p <= 1 for p in scores.values())
                or abs(sum(scores.values()) - 1) > 1e-6
                or max(names, key=scores.get) != body[key + "_label"]):
            raise ValueError(f"Invalid {key} response for {row['id']}")
        labels.append(names.index(body[key + "_label"]))
    return ms, labels


def measure(data, name, precision, expected_id, *, dual_graph=False, run=RUN):
    directory = run / (name + ("-test" if precision == "bf16" else "-int4-test"))
    report, rows, probs = canonical(directory, data, "test")
    if report["artifact_id"] != expected_id or report["precision"] != precision or len(rows) < N:
        raise ValueError(f"Unmatched batch reference for {directory}")
    runtime = Runtime(run / name, precision)
    if dual_graph:
        runtime.enable_graph(dict(text="hello", sender="unknown"), 192, solve=True)
    size = len(rows) if dual_graph else N
    if runtime.meta["artifact_id"] != expected_id or runtime.meta["dataset_id"] != data.id:
        raise ValueError(f"Unmatched checkpoint for {name}")
    with server(runtime, 0) as httpd:
        thread = Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            for row in data.rows("validation")[:WARMUP]:
                request(httpd.server_port, row, precision)
            before = runtime.graph.count if dual_graph else 0
            samples = [request(httpd.server_port, row, precision) for row in rows[:size]]
        finally:
            httpd.shutdown()
            thread.join()
    times, labels = zip(*samples)
    different = np.any(answers(probs[:size]) != labels, axis=1)
    extra = {}
    if dual_graph:
        target = [r["target"] for r in rows]
        extra = dict(graph_width=192, solve=True, graph_replays=runtime.graph.count - before,
                     holdout_rows=size, joint_accuracy=float(np.all(np.array(labels) == target, axis=1).mean()),
                     risk_accuracy=float((np.array(labels)[:, 0] == np.array(target)[:, 0]).mean()),
                     prefix_latency=latency_stats(times[:N]))
    return dict(model=name, artifact_id=expected_id, precision=precision,
                batch_predictions_sha256=report["predictions_sha256"],
                changed_decisions={rows[i]["id"]: list(labels[i]) for i in np.flatnonzero(different)},
                elapsed_ms=times, **latency_stats(times), **extra)


def development_budgets(data, name, expected_id):
    """Keep the original SMS selection rule and evaluate its transfer to comments."""
    cfg = config(ROOT / "llm.json")
    runtime = Runtime(RUN / name)
    if runtime.meta["artifact_id"] != expected_id or runtime.meta["dataset_id"] != data.id:
        raise ValueError("Selected model differs from the development cohort")
    fast = FastModel.load(RUN / name / "fast")
    print(name, expected_id, runtime.precision, "window", cfg["window"], "batch", cfg["eval_batch_size"])
    for split, domain in (("validation", "sms"), ("video_calibration", "comments")):
        rows = data.rows(split)
        temp = runtime.meta["temperatures"][domain]
        grid = []
        for budget in cfg["budgets"]:
            probs, count = cascade(rows, fast, runtime, temp, cfg, budget)
            entry = dict(budget=budget, llm_rows=count, **quality(rows, probs))
            grid.append(entry)
            print(split, json.dumps(entry, allow_nan=False), flush=True)
        if domain == "sms":
            print("SMS budget selected on validation", choose_budget(grid), flush=True)


def routing_errors(data):
    """Reconstruct the fast decisions and check which errors the locked budget reached."""
    name = read_json(RUN / "ablation-selection/selection.json")["selected"]
    folder = RUN / (name + "-budget")
    report = read_json(folder / "budget.json")
    path = folder / "predictions.jsonl"
    meta = manifest_for(RUN / name)
    if (report["artifact_id"] != meta["artifact_id"] or report["dataset_id"] != data.id or meta["dataset_id"] != data.id
            or report["selected_budget"] != choose_budget(report["validation_grid"])
            or fingerprint(path) != report["predictions_sha256"]):
        raise ValueError("Unmatched routing study")
    predictions = read_jsonl(path)
    exais, source = external_sms(ROOT / ".cache", data)
    if source != report["external_source"]:
        raise ValueError("External corpus mismatch")
    fast = FastModel.load(RUN / name / "fast")
    budget, window = report["selected_budget"], report["window"]
    for split, rows in (("test", data.rows("test")), ("exais_received", exais)):
        saved = [p for p in predictions if p["split"] == split]
        if [(p["id"], p["target"]) for p in saved] != [(r["id"], r["target"]) for r in rows]:
            raise ValueError(f"Unmatched cases on {split}")
        scores = fast.scores([r["text"] for r in rows])
        mask = np.zeros(len(rows), dtype=bool)
        for i in range(0, len(rows), window):
            mask[i + routed_indices(scores[i:i + window], .5, budget)] = True
        targets = np.asarray([r["target"] for r in rows])
        fast_probs = policy_probabilities(np.column_stack((1 - scores, scores)), [r["sender"] for r in rows])
        probs = np.asarray([p["probabilities"] for p in saved])
        before = (answers(fast_probs) != targets).any(axis=1)
        pred = answers(probs)
        after = (pred != targets).any(axis=1)
        selected = next(row for row in report["holdouts"][split] if row["budget"] == budget)
        if (not np.array_equal(mask, [p["routed"] for p in saved])
                or not np.allclose(fast_probs[~mask], probs[~mask], atol=1e-9, rtol=0)
                or any(selected[k] != v for k, v in quality(rows, probs).items())):
            raise ValueError(f"Routing or fast decisions differ on {split}")
        print(name, split, dict(budget=budget, routed=int(mask.sum()), fast_errors=int(before.sum()),
                               errors_sent=int(before[mask].sum()), errors_left_on_fast=int(after[~mask].sum()),
                               errors_after_expert=int(after[mask].sum()), final_errors=int(after.sum()),
                               review_actions=int((pred[:, 1] == ROUTES.index("review")).sum())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--save", action="store_true", help="update the canonical HTTP measurements")
    mode.add_argument("--validation", action="store_true", help="check BF16 development budgets instead of HTTP")
    mode.add_argument("--routing", action="store_true", help="audit the previously locked SMS budget on CPU")
    parser.add_argument("--dual-graph", type=Path, metavar="MODEL", help="test the entire SMS cohort with both heads")
    args = parser.parse_args()
    if args.dual_graph:
        path = args.dual_graph.resolve()
        data = Dataset(path.parent / "data")
        report = measure(data, path.name, "bf16", model_record(path)["artifact_id"],
                         dual_graph=True, run=path.parent)
        report.update(dataset_id=data.id, device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                      cuda=torch.version.cuda, warmup=WARMUP, prefix=N)
        print({k: v for k, v in report.items() if k != "elapsed_ms"})
        if args.save:
            output = (ROOT / "reports/reviewer-audit" if path.parent == RUN else path.parent) / "llm-http.json"
            doc = read_json(output) if output.is_file() else {}
            if doc.get("dataset_id", data.id) != data.id:
                raise ValueError("Existing serving audit used a different dataset")
            doc.setdefault("dual_graph", {})[path.name] = report
            write_json(output, doc)
        return
    data = Dataset(RUN / "data")
    if args.routing:
        return routing_errors(data)
    selection = read_json(RUN / "round-selection/selection.json")
    name = selection["selected"]
    if selection["dataset_id"] != data.id:
        raise ValueError("Unmatched selection dataset")
    if args.validation:
        return development_budgets(data, name, selection["candidates"][name]["artifact_id"])
    controls = {key: model_record(RUN / key) for key in CONTROLS}
    if len({m["files"]["training-ids.jsonl"] for m in controls.values()}) != 1:
        raise ValueError("Unmatched control training IDs")
    jobs = [(key, "bf16", meta["artifact_id"]) for key, meta in controls.items()]
    jobs.extend((name, p, selection["candidates"][name]["artifact_id"]) for p in ("bf16", "int4"))
    results = []
    for model, precision, expected_id in jobs:
        result = measure(data, model, precision, expected_id)
        print(model, precision, latency_stats(result["elapsed_ms"]), "changed:", list(result["changed_decisions"]),
              flush=True)
        results.append(result)
        gc.collect()
        torch.cuda.empty_cache()
    if args.save:
        output = ROOT / "reports/reviewer-audit/llm-http.json"
        existing = read_json(output) if output.exists() else {}
        write_json(output, dict(**{k: v for k, v in existing.items() if k == "dual_graph"},
            dataset_id=data.id, device=torch.cuda.get_device_name(), torch=str(torch.__version__),
            cuda=torch.version.cuda, protocol="loopback /decide, one serial client, new connection per SMS",
            warmup_validation_prefix=WARMUP, test_prefix=N, order=0, results=results))


if __name__ == "__main__":
    main()
