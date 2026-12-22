"""Replay unique SMS through the real loopback server and verify every admission."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import http.client
import json
from pathlib import Path
from threading import Thread
from time import perf_counter

import numpy as np

from risk_funnel.corpus import LABELS, normalize
from risk_funnel.decision.data import ROUTES, VERSION, route_label
from risk_funnel.io import read_json, write_json
from risk_funnel.llm.serving import Cascade, arguments, load, server
from risk_funnel.llm.traffic import routed_mask
from risk_funnel.metrics import metrics


def request(port, packet=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        if packet is None:
            conn.request("GET", "/metrics")
        else:
            conn.request("POST", "/decide", packet, {"Content-Type": "application/json"})
        response = conn.getresponse()
        body = json.loads(response.read())
        if response.status != 200:
            raise RuntimeError(f"Cascade returned HTTP {response.status}")
        return body
    finally:
        conn.close()


def latency(times):
    return dict(requests=len(times), **{f"p{p}_ms": float(np.percentile(times, p)) for p in (50, 95, 99)})


def measure(rows, clients, **kwargs):
    policy, fast = kwargs["policy"], kwargs["fast"]
    packets = [json.dumps(dict(text=r["text"], sender=r["sender"])).encode() for r in rows]

    def call(i):
        start = perf_counter()
        body = request(httpd.server_port, packets[i])
        return body["sequence"], i, body, (perf_counter() - start) * 1000

    with Cascade(**kwargs) as cascade, server(cascade, 0) as httpd:
        thread = Thread(target=httpd.serve_forever, kwargs={"poll_interval": .05}, daemon=True)
        thread.start()
        try:
            with ThreadPoolExecutor(max_workers=clients) as pool:
                start = perf_counter()
                results = list(pool.map(call, range(len(rows))))
                elapsed = perf_counter() - start
            stats = request(httpd.server_port)
        finally:
            httpd.shutdown()
            thread.join()
    # The admission lock defines stream order, not the client submission order.
    results.sort()
    scores = fast.scores([normalize(rows[i]["text"]) for _, i, _, _ in results])
    mask = routed_mask(scores, policy.budget, policy.center, stats["radius"]["sms"], policy.window)
    paths = Counter(body["path"] for _, _, body, _ in results)
    if (stats["paths"] != paths or stats["received"] != len(rows) or stats["reserved"] != mask.sum()
            or not paths["expert"] <= stats["expert_rows"] <= stats["reserved"]):
        raise ValueError("Counter or budget mismatch")
    predictions = np.empty((len(rows), 2), dtype=int)
    trace = []
    for pos, (sequence, i, body, ms) in enumerate(results):
        path, score = body["path"], body["risk"]["spam"]
        cut = policy.expert_cut if path == "expert" else policy.fast_cut
        sender = rows[i]["sender"]
        risk = int(score >= cut)
        action = route_label(risk, sender)
        if (sequence != pos + 1 or (path != "fast") != mask[pos] or body["policy_version"] != VERSION
                or body["sender"] != sender or body["domain"] != "sms" or body["threshold"] != cut
                or body["precision"] != (policy.precision if path == "expert" else None)
                or body["risk_label"] != LABELS[risk] or body["route_label"] != ROUTES[action]
                or (path != "expert" and abs(scores[pos] - score) > 1e-9)):
            raise ValueError(f"Cascade replay mismatch at sequence {sequence}")
        predictions[i] = risk, action
        trace.append([i, path, score, ms])
    target = np.asarray([r["target"] for r in rows])
    quality = metrics(target[:, 0], predictions[:, 0])
    quality["joint_accuracy"] = float(np.mean(np.all(target == predictions, axis=1)))
    return dict(clients=clients, wall_seconds=elapsed, throughput_rps=len(rows)/elapsed, quality=quality,
                latency=latency([r[-1] for r in trace]), metrics=stats, trace=trace,
                by_path={p: latency([r[-1] for r in trace if r[1] == p]) for p in paths})


def compare_batching(rows, clients, settings, batch_size, wait_ms):
    limits = replace(settings["limits"], batch_size=batch_size, wait_ms=wait_ms)
    result = measure(rows, clients, **dict(settings, limits=limits))
    print("batch comparison", clients, result["latency"], result["metrics"]["paths"], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--clients", nargs="+", type=int, default=[1, 8])
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--compare-batching", nargs=2, type=int, metavar=("BATCH", "WAIT_MS"),
                        help="Also replay the largest client group with these batch settings")
    parser.add_argument("--compare-pinned", action="store_true",
                        help="Repeat peak concurrency with pinned layer transfers and original batch settings")
    parser.add_argument("--compare-solve", action="store_true",
                        help="Also test triangular solve with singletons and no batch wait")
    parser.add_argument("--compare-eager", action="store_true",
                        help="Also measure one serial client with graph replay disabled")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if (len(set(args.clients)) != len(args.clients) or min(args.clients) < 1
            or max(args.clients) > min(args.samples, 64)):
        parser.error("Supply distinct client counts between 1 and min(samples, 64)")
    if args.compare_solve and (not args.compare_eager or args.graph_solve or args.graph_width is None):
        parser.error("Solve comparison requires --compare-eager and --graph-width, without --graph-solve")
    data, meta, kwargs = load(args)
    if args.compare_pinned and (not kwargs["runtime"] or not kwargs["runtime"].layerwise or kwargs["runtime"].pinned):
        parser.error("--compare-pinned requires a layerwise expert with ordinary host memory")
    rows = data.rows("test")[:args.samples]
    if len(rows) != args.samples:
        parser.error("Sample count exceeds the SMS holdout")
    env = dict(device="cpu", warmup_validation_rows=0)
    if runtime := kwargs["runtime"]:
        import torch
        warm = data.rows("validation")[:args.batch_size]
        runtime.scores(warm[:1], 1)
        runtime.scores(warm, args.batch_size)
        env.update(device=torch.cuda.get_device_name(runtime.device), torch=str(torch.__version__),
                   cuda=torch.version.cuda, warmup_validation_rows=[1, len(warm)],
                   int4_layers=runtime.int4_layers, fp8_layers=runtime.fp8_layers,
                   layerwise=runtime.layerwise, pinned=runtime.pinned)
    graph = runtime.graph if runtime else None
    env.update(graph_width=args.graph_width, graph_solve=args.graph_solve)
    comparison = None
    if args.compare_eager:
        if graph is None or 1 not in args.clients:
            parser.error("Graph comparison requires --graph-width and a serial client")
        runtime.graph = None
        runtime.scores(warm[:1], 1)
        eager = measure(rows, 1, **kwargs)
        runtime.graph = graph
        print("eager", eager["latency"], eager["metrics"]["paths"], flush=True)
    def sweep(active, settings):
        records = []
        for count in args.clients:
            before = active.count if active else 0
            result = measure(rows, count, **settings)
            result["graph_replays"] = active.count - before if active else 0
            if count == 1 and args.compare_eager:
                policy = settings["policy"]
                changes, delta = [], []
                for left, right in zip(eager["trace"], result["trace"], strict=True):
                    if left[:2] != right[:2] or left[1] not in ("fast", "expert"):
                        raise ValueError("Graph comparison needs matching paths and no fallback")
                    cut = policy.expert_cut if left[1] == "expert" else policy.fast_cut
                    if (left[2] >= cut) != (right[2] >= cut):
                        changes.append(rows[left[0]]["id"])
                    if left[1] == "expert":
                        delta.append(abs(left[2] - right[2]))
                result.update(changed_vs_eager=changes, max_abs_expert_spam_delta=max(delta, default=0.))
            records.append(result)
            print(count, result["latency"], result["metrics"]["paths"], result["throughput_rps"], flush=True)
        return records

    results = sweep(graph, kwargs)
    batching = None
    if args.compare_batching:
        batching = compare_batching(rows, max(args.clients), kwargs, *args.compare_batching)
    if args.compare_eager:
        comparison = dict(eager=eager)
    solve = None
    if args.compare_solve:
        runtime.graph = None
        runtime.enable_graph(dict(sender="unknown", text="hello"), args.graph_width, solve=True)
        solve = sweep(runtime.graph, dict(kwargs, limits=replace(kwargs["limits"], batch_size=1, wait_ms=0.)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = dict(dataset_id=data.id, artifact_id=meta["artifact_id"], environment=env,
                  protocol="loopback HTTP, new connection per SMS, counters reset for each client count",
                  test_prefix=len(rows), trace_columns_in_admission_order=["test_index", "path", "spam", "elapsed_ms"],
                  results=results, serial_comparison=comparison, solve_singleton=solve)
    if batching:
        report["batch_comparison"] = batching
    if args.compare_pinned:
        runtime.pin_layers()
        report["pinned_comparison"] = measure(rows, max(args.clients), **kwargs)
    if args.recall_priority:
        collection = read_json(args.out) if args.out.exists() else {"dataset_id": data.id}
        if collection["dataset_id"] != data.id:
            raise ValueError("Different HTTP datasets")
        collection.setdefault("recall_priority", {})[meta["artifact_id"]] = report
        report = collection
    elif args.out.exists():
        previous = read_json(args.out)
        if previous.get("dataset_id") == data.id and previous.get("recall_priority"):
            report["recall_priority"] = previous["recall_priority"]
    write_json(args.out, report)


if __name__ == "__main__":
    main()
