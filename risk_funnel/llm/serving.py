"""Loopback HTTP cascade with a shared call cap, bounded expert queue and automatic fallback."""
import argparse
from collections import Counter, deque
from concurrent.futures import Future
from contextlib import AbstractContextManager
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Lock, Thread
from time import monotonic

import numpy as np

from ..corpus import LABELS, normalize
from ..decision.data import ROUTES, SENDERS, VERSION, route_label
from ..decision.evaluation import policy_probabilities, probabilities
from ..decision.revision_data import fingerprint
from ..fast import FastModel
from ..io import read_json
from .data import Dataset, digest, model_record
from .traffic import Admission, validation_radius


@dataclass(frozen=True)
class Policy:
    budget: float
    window: int = 100
    fast_cut: float = .5
    expert_cut: float = .5
    precision: str = "bf16"
    radius: float | None = None
    recall_priority: bool = False

    @property
    def center(self):
        return .5 if self.recall_priority else self.fast_cut

    def parameters(self):
        params = asdict(self)
        if not self.recall_priority:
            del params["recall_priority"]
        return params

    def __post_init__(self):
        Admission(self.budget, self.window, self.fast_cut)
        if type(self.recall_priority) is not bool:
            raise ValueError("Invalid recall mode")
        if (self.precision not in ("bf16", "int4", "fp8") or not 0 <= self.expert_cut <= 1
                or (self.radius is not None and not 0 <= self.radius <= 1)):
            raise ValueError("Invalid precision, expert threshold or uncertainty radius")


@dataclass(frozen=True)
class Limits:
    batch_size: int = 4
    wait_ms: float = 2.
    queue_size: int = 32
    timeout_ms: float = 5000.
    trip_after: int = 3
    cooldown_s: float = 30.

    def __post_init__(self):
        if (min(self.batch_size, self.queue_size, self.trip_after) < 1 or self.wait_ms < 0
                or self.timeout_ms <= self.wait_ms or self.cooldown_s <= 0
                or not all(math.isfinite(v) for v in asdict(self).values())):
            raise ValueError("Invalid batching, timeout or fallback settings")


def histogram(scores):
    return np.histogram(scores, bins=10, range=(0., 1.))[0] / len(scores)


class Cascade(AbstractContextManager):
    """All domains and clients share one admission counter and one GPU worker."""
    def __init__(self, fast, runtime, policy, development_scores, limits=Limits(), events=None):
        if policy.budget and (runtime is None or runtime.precision != policy.precision):
            raise ValueError("Expert precision differs from the chosen policy")
        self.fast, self.runtime, self.policy, self.limits = fast, runtime, policy, limits
        self.gate = Admission(policy.budget, policy.window, policy.center)
        self.radius = {k: (policy.radius if policy.radius is not None else
                           validation_radius(v, policy.budget, policy.center))
                       for k, v in development_scores.items()}
        self.reference = {k: histogram(v) for k, v in development_scores.items()}
        self.recent = {k: deque(maxlen=policy.window) for k in development_scores}
        self.lock = Lock()
        self.events = events
        self.event_lock = Lock()
        self.event_errors = 0
        self.paths = Counter()
        self.batches = Counter()
        self.failures = self.trips = 0
        self.paused_until = 0.
        self.queue = Queue(maxsize=limits.queue_size)
        self.worker = Thread(target=self._worker, daemon=True)
        self.worker.start()

    def __exit__(self, *args):
        self.queue.put(None)
        self.worker.join()

    def _worker(self):
        # Do not run the expert in HTTP request threads. Only admitted rows wait
        # for a microbatch, with one deadline measured from the first row.
        while (job := self.queue.get()) is not None:
            batch = [job]
            deadline = monotonic() + self.limits.wait_ms / 1000
            stop = False
            while len(batch) < self.limits.batch_size:
                try:
                    nxt = self.queue.get(timeout=max(0., deadline - monotonic()))
                except Empty:
                    break
                if nxt is None:
                    stop = True
                    break
                batch.append(nxt)
            active = [(row, f) for row, f in batch if f.set_running_or_notify_cancel()]
            if active:
                self._infer(active)
            if stop:
                break

    def _infer(self, batch):
        with self.lock:
            if monotonic() < self.paused_until:
                for _, future in batch:
                    future.set_result(("paused", None))
                return
            self.batches[len(batch)] += 1
        try:
            logits = self.runtime.scores([row for row, _ in batch], self.limits.batch_size)
            temps = self.runtime.meta["temperatures"]
            scores = [float(probabilities(logits[i:i+1], temps[row["domain"]])[0, 1])
                      for i, (row, _) in enumerate(batch)]
            if not all(0 <= p <= 1 for p in scores):
                raise ValueError("Invalid expert scores")
        except Exception:
            # A failed batch may have consumed GPU time. Keep all its reservations.
            for _, future in batch:
                future.set_result(("expert_error", None))
            return
        for (_, future), score in zip(batch, scores):
            future.set_result(("expert", score))

    def _submit(self, row):
        future = Future()
        try:
            self.queue.put_nowait((row, future))
        except Full:
            return "queue_full", None
        try:
            return future.result(timeout=self.limits.timeout_ms / 1000)
        except TimeoutError:
            future.cancel()
            return "timeout", None

    def decide(self, item):
        if (not isinstance(item, dict) or set(item) - {"sender", "text", "domain"}
                or item.get("sender") not in SENDERS or not isinstance(item.get("text"), str)
                or len(item["text"]) > 10000 or not (text := normalize(item["text"]))):
            raise ValueError("Expected nonempty text up to 10000 characters, sender and optional domain")
        domain = item.get("domain", "sms")
        if not isinstance(domain, str) or domain not in self.radius:
            raise ValueError("Unsupported domain for this policy")
        sender = item["sender"]
        text.encode("utf-8")  # Reject unpaired surrogates before reserving a call.
        score = float(self.fast.scores([text])[0])
        with self.lock:
            self.recent[domain].append(score)
            admitted = self.gate.reserve(score, self.radius[domain])
            sequence = self.gate.seen
            paused = monotonic() < self.paused_until
        path, cut = "fast", self.policy.fast_cut
        if admitted:
            if paused:
                path = "paused"
            else:
                path, result = self._submit(dict(text=text, sender=sender, domain=domain))
                if path == "expert":
                    score, cut = result, self.policy.expert_cut
        with self.lock:
            self.paths[path] += 1
            if path == "expert":
                self.failures = 0
            elif path in ("timeout", "expert_error") and monotonic() >= self.paused_until:
                self.failures += 1
                if self.failures >= self.limits.trip_after:
                    self.trips += 1
                    self.failures = 0
                    self.paused_until = monotonic() + self.limits.cooldown_s
        # Thresholds affect actions, never the probability distribution.
        risk = int(score >= cut)
        p = policy_probabilities([[1 - score, score]], [sender])[0]
        result = dict(sequence=sequence, path=path, precision=self.policy.precision if path == "expert" else None,
                      policy_version=VERSION, sender=sender, domain=domain, threshold=cut,
                      risk=dict(zip(LABELS, p[:2])), route=dict(zip(ROUTES, p[2:])),
                      risk_label=LABELS[risk], route_label=ROUTES[route_label(risk, sender)])
        if self.events is not None:
            try:
                with self.event_lock:
                    result["request_id"] = self.events.record(
                        text, sender, domain, result["risk_label"], result["route_label"],
                        path == "expert", result["precision"] or "fast")
            except (OSError, ValueError):
                with self.lock:
                    self.event_errors += 1
        return result

    def metrics(self):
        with self.lock:
            drift = {}
            for domain, scores in self.recent.items():
                distance = float(abs(histogram(scores) - self.reference[domain]).sum() / 2) if scores else None
                drift[domain] = dict(rows=len(scores), fast_score_total_variation=distance)
            return dict(received=self.gate.seen, reserved=self.gate.reserved, paths=dict(self.paths),
                        expert_rows=sum(n * count for n, count in self.batches.items()),
                        batch_sizes=dict(self.batches), queue_depth=self.queue.qsize(), trips=self.trips,
                        paused=monotonic() < self.paused_until, drift=drift, radius=self.radius,
                        logging=self.events is not None, event_errors=self.event_errors,
                        policy=self.policy.parameters(), limits=asdict(self.limits))


class Loopback(ThreadingHTTPServer):
    request_queue_size = 64
    daemon_threads = False  # Let outstanding decisions finish before closing the GPU worker.


def server(cascade, port):
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(10)

        def respond(self, status, data):
            content = json.dumps(data, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            if self.path == "/metrics":
                self.respond(200, cascade.metrics())
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/decide":
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 65536:
                    raise ValueError("Invalid request size")
                result = cascade.decide(json.loads(self.rfile.read(size)))
            except (ValueError, TypeError, RecursionError):
                self.respond(400, {"error": "Invalid request or unsupported domain"})
            else:
                self.respond(200, result)

        def log_message(self, *args):
            pass
    return Loopback(("127.0.0.1", port), Handler)


def arguments(parser):
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--graph-solve", action="store_true", help="Short-sequence triangular solve inside graph")
    parser.add_argument("--graph-width", type=int, help="Capture BF16 singletons up to this many tokens")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--policy", type=Path, help="Use the frozen SMS validation selection")
    parser.add_argument("--recall-priority", action="store_true", help="Use the recall selection inside --policy")
    group.add_argument("--budget", type=float, help="Explicit experiment with a fixed fraction cap")
    parser.add_argument("--precision", choices=("bf16", "int4", "fp8"))
    for name in ("fast_cut", "expert_cut", "radius", "window"):
        parser.add_argument("--" + name.replace("_", "-"), type=int if name == "window" else float)
    for name, value in asdict(Limits()).items():
        parser.add_argument("--" + name.replace("_", "-"), type=type(value), default=value)


def load(args):
    data = Dataset(args.data)
    meta = model_record(args.model)
    if data.id != meta["dataset_id"]:
        raise ValueError("Model and development dataset mismatch")
    fields = ("budget", "fast_cut", "expert_cut", "radius", "window", "precision")
    overrides = {name: getattr(args, name) for name in fields if getattr(args, name) is not None}
    if args.recall_priority and not args.policy:
        raise ValueError("--recall-priority requires --policy")
    if args.policy:
        record = read_json(args.policy)
        experiment = record.get("recall_priority", {}) if args.recall_priority else record
        selected = experiment.get("selected")
        expected_id = digest(dict(dataset_id=data.id, artifact_id=meta["artifact_id"], selected=selected))
        if (overrides or experiment.get("policy_id") != expected_id or record["dataset_id"] != data.id
                or record["artifact_id"] != meta["artifact_id"] or not isinstance(selected, dict)
                or selected.get("recall_priority", False) is not args.recall_priority
                or any(selected.get(name) is None for name in fields)):
            raise ValueError("Require an intact SMS policy for this model and dataset without overrides")
        policy = Policy(**selected)
    else:
        policy = Policy(**overrides)
    limits = Limits(**{k: getattr(args, k) for k in asdict(Limits())})
    if policy.recall_priority:
        from .cost import recall_front
        fast = recall_front(data, meta["recipe"]["seed"])
    else:
        for name in ("fast/vocabulary.json", "fast/weights.npz"):
            if fingerprint(args.model / name) != meta["files"][name]:
                raise ValueError("Fast classifier fingerprint mismatch")
        fast = FastModel.load(args.model / "fast")
    splits = {"sms": "validation"}
    if not args.policy and meta["recipe"]["adapt_comments"]:
        splits["comments"] = "video_calibration"
    dev = {domain: fast.scores([r["text"] for r in data.rows(split)]) for domain, split in splits.items()}
    runtime = None
    if args.graph_solve and args.graph_width is None:
        raise ValueError("Use --graph-width with --graph-solve")
    if policy.budget:
        from .model import Runtime
        runtime = Runtime(args.model, policy.precision)
        if args.graph_width is not None:
            runtime.enable_graph(dict(sender="unknown", text="hello"), args.graph_width, args.graph_solve)
    elif args.graph_width is not None:
        raise ValueError("Graph replay requires expert traffic")
    return data, meta, dict(fast=fast, runtime=runtime, policy=policy, development_scores=dev, limits=limits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--events", type=Path, help="Opt in to storing normalized event text for feedback")
    args = parser.parse_args()
    _, meta, kwargs = load(args)
    if args.events:
        from .events import EventLog
        kwargs["events"] = EventLog(args.events, meta, kwargs["policy"].parameters())
    with Cascade(**kwargs) as cascade, server(cascade, args.port) as httpd:
        print(f"127.0.0.1:{httpd.server_port} {meta['artifact_id']}", flush=True)
        httpd.serve_forever()


if __name__ == "__main__":
    main()
