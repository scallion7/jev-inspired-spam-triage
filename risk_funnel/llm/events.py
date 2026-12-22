"""Optional local SMS feedback journal and independent automatic labelling of a fixed time interval."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from ..corpus import LABELS, template_families
from ..decision.data import ROUTES, SENDERS, VERSION, route_label
from ..decision.evaluation import read_jsonl
from ..io import read_json, write_json
from .__main__ import config
from .data import Dataset, digest, model_record
from .labels import consensus, read_ballots, vote


class EventLog:
    """Called only when explicitly enabled. Normalized text may still contain private data."""
    def __init__(self, path, meta, policy=None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.source = dict(dataset_id=meta["dataset_id"], artifact_id=meta["artifact_id"], policy=VERSION,
                           operating_policy=digest(policy))

    def record(self, text, sender, domain, risk_label, route_label, routed, precision):
        key = uuid4().hex
        event = dict(**self.source, request_id=key, time=datetime.now(timezone.utc).isoformat(),
                     text=text, sender=sender, domain=domain, risk_label=risk_label, route_label=route_label,
                     routed=routed, precision=precision)
        with open(self.path, "a", encoding="utf-8", opener=lambda p, f: os.open(p, f, 0o600)) as stream:
            stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
        return key


def instant(s):
    value = datetime.fromisoformat(s)
    if value.utcoffset() is None:
        raise ValueError("Supply ISO 8601 timestamps with timezone")
    return value.astimezone(timezone.utc)


def select(events, data, meta, start, stop, fraction, extra_reserved=()):
    if start >= stop or not 0 <= fraction <= 1 or data.id != meta["dataset_id"]:
        raise ValueError("Check time range, classifier and sampling fraction")
    events = sorted((r for r in events if r["domain"] == "sms" and instant(r["time"]) < stop),
                    key=lambda r: (instant(r["time"]), r["request_id"]))
    if len({r["request_id"] for r in events}) != len(events):
        raise ValueError("Duplicate request ID")
    # Only message bodies enter the overlap check. No held-out label drives sampling.
    reserved = [r["text"] for s in ("train", "feedback", "validation", "test", "external") for r in data.rows(s)]
    reserved.extend(extra_reserved)
    groups = template_families(reserved + [r["text"] for r in events])
    used = set(groups[:len(reserved)])
    counts, selected, policies = Counter(), [], set()
    for row, family in zip(events, groups[len(reserved):], strict=True):
        old = family in used
        used.add(family)  # Prevent repeated sampling, including earlier time intervals.
        if instant(row["time"]) < start:
            continue
        if (row["artifact_id"] != meta["artifact_id"] or row["dataset_id"] != data.id
                or row["policy"] != VERSION):
            counts["other_version"] += 1
            continue
        policies.add(row["operating_policy"])
        if len(policies) > 1:
            raise ValueError("Use a single operating policy in a feedback interval")
        if old:
            counts["duplicate_or_reserved"] += 1
            continue
        if (row["sender"] not in SENDERS or row["risk_label"] not in LABELS
                or row["route_label"] != ROUTES[route_label(LABELS.index(row["risk_label"]), row["sender"])]
                or not row["text"].strip() or type(row["routed"]) is not bool):
            raise ValueError("Invalid decision journal")
        score = int(digest(row["request_id"])[:12], 16) / 2**48
        if not row["routed"] and score >= fraction:
            counts["unsampled_fast"] += 1
            continue
        key = sha256(row["text"].encode()).hexdigest()[:20]
        selected.append(dict(row, id=key, family=key))
        counts["expert" if row["routed"] else "sampled_fast"] += 1
    return selected, dict(counts)


def analyse(rows, data, meta, directory, threshold, judges, *, generate=False, cfg=None, judge_memory_gib=None):
    cohort = digest([data.id, meta["artifact_id"], rows])
    by_id = {r["id"]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("Repeated event text")
    ballots, hashes = {}, {}
    if rows:
        for role in ("teacher", "reviewer"):
            path = directory / role
            if generate and not path.exists():
                teacher = role == "teacher"
                budget = judge_memory_gib if judge_memory_gib is not None else (21 if teacher else None)
                args = SimpleNamespace(out=path, role=role, shard=budget is not None, gpu_memory_gib=budget,
                                       layer_group_rows=None, resume=True)
                vote(args, cfg, cohort=(cohort, rows))
            ballots[role], manifest = read_ballots(path, role, SimpleNamespace(id=cohort), set(by_id),
                                                   require_orders=True)
            if manifest["base"] != judges[role]:
                raise ValueError("Different judge checkpoint, expected pinned revision")
            hashes[role] = manifest["sha256"]
    if judges["teacher"] == judges["reviewer"] or not .5 <= threshold <= 1:
        raise ValueError("Require two different judges and a valid confidence threshold")
    decisions, admitted, stats = [], [], Counter()
    for key, event in by_id.items():
        p = ballots["teacher"][key]
        label, flag = consensus(p, ballots["reviewer"][key], threshold)
        decisions.append(dict(id=key, request_id=event["request_id"], flag=flag))
        stats[flag] += 1
        if flag == "consensus":
            sender = event["sender"]
            source = [LABELS.index(event["risk_label"]), ROUTES.index(event["route_label"])]
            target = [label, route_label(label, sender)]
            if source != target:
                stats["expert_disagreement" if event["routed"] else "fast_disagreement"] += 1
            admitted.append(dict(id=key, family=key, text=event["text"], sender=sender,
                                 source_target=source, target=target, teacher_spam=p["spam"], routed=event["routed"]))
    return dict(cohort=cohort, ballots=hashes, decisions=decisions, counts=dict(stats)), admitted


def external_reserve(data, cache):
    from .validation import external_sms
    rows, audit = external_sms(cache, data)
    return [r["text"] for r in rows], audit["ordered_ids_sha256"]


def incoming_rows(path, data, meta):
    result = read_json(path)
    if (result.pop("feedback_id") != digest(result) or result["artifact_id"] != meta["artifact_id"]
            or result["dataset_id"] != data.id):
        raise ValueError("Different live feedback cohort or model")
    reserve, signature = external_reserve(data, path.parent / result["cache"])
    if signature != result["external_reserve"]:
        raise ValueError("External benchmark has changed")
    events = read_jsonl(path.parent / result["journal"])
    rows, filters = select(events, data, meta, instant(result["start"]), instant(result["stop"]),
                           result["fast_fraction"], reserve)
    audit, admitted = analyse(rows, data, meta, path.parent, result["threshold"], result["judges"])
    if audit != result["audit"] or filters != result["filters"]:
        raise ValueError("Feedback journal or ballots have changed")
    return admitted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("events", "model", "data", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--start", type=instant, required=True)
    parser.add_argument("--stop", type=instant, required=True, help="Exclusive cutoff, later messages remain unseen")
    parser.add_argument("--fast-fraction", type=float, default=.1)
    parser.add_argument("--judge-memory-gib", type=int,
                        help="GPU placement budget for each sequential judge, with CPU backing")
    parser.add_argument("--config", type=Path, default=Path("llm.json"))
    args = parser.parse_args()
    if args.judge_memory_gib is not None and args.judge_memory_gib < 1:
        parser.error("The judge placement budget must be positive")
    if args.stop > datetime.now(timezone.utc):
        parser.error("Only closed time intervals can be ingested")
    data, meta, cfg = Dataset(args.data), model_record(args.model), config(args.config)
    reserve, signature = external_reserve(data, args.cache)
    rows, filters = select(read_jsonl(args.events), data, meta, args.start, args.stop, args.fast_fraction, reserve)
    args.out.mkdir(parents=True, exist_ok=True)
    judges = {role: cfg[role] for role in ("teacher", "reviewer")}
    audit, admitted = analyse(rows, data, meta, args.out, cfg["confidence"], judges, generate=True, cfg=cfg,
                              judge_memory_gib=args.judge_memory_gib)
    result = dict(dataset_id=data.id, artifact_id=meta["artifact_id"], start=args.start.isoformat(),
                  stop=args.stop.isoformat(), fast_fraction=args.fast_fraction, filters=filters, judges=judges,
                  external_reserve=signature, cache=os.path.relpath(args.cache, args.out),
                  threshold=cfg["confidence"], journal=os.path.relpath(args.events, args.out), audit=audit)
    dest = args.out / "feedback.json"
    record = dict(result, feedback_id=digest(result))
    if dest.exists() and read_json(dest) != record:
        raise ValueError("Different time window, data or settings at this output path")
    write_json(dest, record)
    print("Sampled", filters, "governance", audit["counts"], "admitted", len(admitted))


if __name__ == "__main__":
    main()
