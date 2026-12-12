import csv
import hashlib
import math
from collections import Counter
from fractions import Fraction
from statistics import median

import numpy as np

from .io import read_json
from .metrics import metrics


def verify(directory):
    """Independently reconcile a completed run's row ledgers and published metrics."""
    def rows(filename):
        with (directory / filename).open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    def check(condition, message):
        if not condition:
            raise ValueError(f"Run verification failed: {message}")

    report = read_json(directory / "report" / "metrics.json")
    policy = read_json(directory / "policy.json")
    check(report["policy"] == policy and read_json(directory / "config.json") == report["config"], "frozen settings")
    digest = hashlib.sha256((directory / "splits.csv").read_bytes()).hexdigest()
    check(digest == report["split_manifest_sha256"], "split manifest fingerprint")
    assignments = rows("splits.csv")
    seen, owners = set(), {}
    for item in assignments:
        key, group, part = item["id"], item["family"], item["split"]
        check(key not in seen, "duplicate message ID")
        check(owners.setdefault(group, part) == part, "template crosses splits")
        seen.add(key)
    for part, expected in report["splits"].items():
        assigned = [s for s in assignments if s["split"] == part]
        check(expected == dict(n=len(assigned), spam=sum(s["label"] == "spam" for s in assigned),
                               families=len({s["family"] for s in assigned})), f"{part} split counts")

    pool = {s["id"] for s in assignments if s["split"] == "feedback"}
    reviewed = rows("feedback.csv")
    reviewed_ids = {r["id"] for r in reviewed}
    if (directory / "review-queue.csv").exists():  # Read older runs without regenerating their queue.
        queue = [s["id"] for s in rows("review-queue.csv")]
    else:
        queue = [r["id"] for r in reviewed] + report["feedback"].get("unused_ids", [])
    check(len(queue) == report["feedback"]["queued"], "feedback sample size")
    source = {r["id"]: r["label"] for r in assignments if r["split"] == "feedback"}
    for row in reviewed:
        if report["feedback"]["source"] == "uci_label_replay":
            check(row["review_label"] == source.get(row["id"]), "feedback reference label")
        actual, predicted = row["review_label"] == "spam", float(row["v0_score"]) >= .5
        check(row["review_label"] in ("ham", "spam") and row["prediction"] == ("spam" if predicted else "ham")
              and row["outcome"] == (("TN", "FP"), ("FN", "TP"))[actual][predicted], "feedback decisions")
    check(len(set(queue)) == len(queue) and set(queue) <= pool, "feedback queue membership")
    check(len(reviewed_ids) == len(reviewed) and reviewed_ids <= set(queue), "review membership")
    check(len(reviewed) == report["feedback"]["reviewed"], "feedback count")
    check(dict(Counter(r["outcome"] for r in reviewed)) == report["feedback"]["active_outcomes"], "feedback outcomes")
    has_random = "random_ledger" in report["feedback"] or (directory/"feedback-random.csv").is_file()
    if has_random:
        controls = rows("feedback-random.csv")
        pool_rows = sorted((s for s in assignments if s["split"] == "feedback"), key=lambda s: s["id"])
        picks = np.random.default_rng(report["config"]["seed"]).choice(len(pool_rows), len(reviewed), replace=False)
        check([r["id"] for r in controls] == [pool_rows[i]["id"] for i in picks], "random control selection")
        outcomes = Counter()
        for row, i in zip(controls, picks):
            actual, predicted = pool_rows[i]["label"] == "spam", float(row["v0_score"]) >= .5
            outcome = (("TN", "FP"), ("FN", "TP"))[actual][predicted]
            check(row["review_label"] == pool_rows[i]["label"] and row["outcome"] == outcome, "random review")
            outcomes[outcome] += 1
        check(len(controls) == report["feedback"]["random_reviewed"] and
              dict(outcomes) == report["feedback"]["random_outcomes"], "random feedback outcomes")

    test = rows("test_predictions.csv")
    held_out = [s for s in assignments if s["split"] == "test"]
    check([(r["id"], r["family"], int(r["label"])) for r in test] ==
          [(s["id"], s["family"], int(s["label"] == "spam")) for s in held_out], "held-out IDs, order or labels")
    actual = [int(r["label"]) for r in test]
    for name, rule in policy["policies"].items():
        measured = report["funnel"][name]
        counted = metrics(actual, [int(row[name]) for row in test])
        check(all(math.isclose(measured[k], value) for k, value in counted.items()), f"{name} confusion or metrics")
        limit = Fraction(str(rule["budget"]))
        windows = [test[i:i + rule["window"]] for i in range(0, len(test), rule["window"])]
        expected = len(test) if rule["expert_only"] else sum(int(len(w) * limit) for w in windows)
        check(measured["expert_items"] == expected, f"{name} BERT volume")
        times = measured["elapsed_ms"]
        check(len(times) == report["config"]["benchmark_repeats"] and all(math.isfinite(t) and t > 0 for t in times),
              f"{name} timing samples")
        milliseconds = median(times) * 1000 / len(test)
        cny = milliseconds * 10 / 3_600_000 * report["config"]["worker_cny_per_hour"]
        check(math.isclose(milliseconds, measured["ms_per_1000"]) and
              math.isclose(cny, measured["estimated_cny_per_10000"]), f"{name} elapsed time or cost")
        if name == policy["primary"]:
            for window in windows:
                check(sum(r["primary_stage"] == "expert" for r in window) == int(len(window) * limit),
                      "primary per-window budget")
            for row in test:
                cut = rule["expert_cut"] if row["primary_stage"] == "expert" else rule["fast_cut"]
                check((float(row["primary_score"]) >= cut) == bool(int(row[name])), "primary decision threshold")
    for name, stats in report["ablation_at_050"].items():
        counted = metrics(actual, [int(r[f"{name}_at_050"]) for r in test])
        check(all(math.isclose(stats[k], v) for k, v in counted.items()), f"{name} feedback ablation")
    primary = policy["primary"]
    check({r["id"] for r in rows("test_errors.csv")} == {r["id"] for r in test if r[primary] != r["label"]},
          "held-out bad cases")
    result = f"Verified {len(seen)} split IDs, {len(reviewed)} reviews, {len(test)} test predictions and {len(policy['policies'])} policies."
    return result if has_random else result + " Legacy run has no row-level random review ledger."
