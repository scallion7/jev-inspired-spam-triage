"""Recompute the reviewer audit and the CPU word-model adaptation control."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from risk_funnel.decision.evaluation import answers, policy_probabilities
from risk_funnel.fast import FastModel
from risk_funnel.io import read_json
from risk_funnel.llm.data import Dataset, as_messages
from risk_funnel.llm.labels import order_stable, read_ballots
from risk_funnel.metrics import metrics

ROOT = Path(__file__).resolve().parents[1]


def audit_rows(run, threshold):
    data = Dataset(run / "data")
    inputs = [(split, row) for split in ("train", "feedback") for row in data.rows(split)]
    ids = {row["id"] for _, row in inputs}
    if len(ids) != len(inputs):
        raise ValueError("Duplicate training/feedback ID")
    ballots, _ = read_ballots(run / "reviewer", "reviewer", data, ids, require_orders=True)
    rows = []
    for split, row in inputs:
        ballot = ballots[row["id"]]
        a, b, p = (ballot[k] for k in ("spam_ab", "spam_ba", "spam"))
        prediction = int(p >= .5)
        rows.append(dict(row, split=split, flip=(a >= .5) != (b >= .5),
                         tie=.5 in (a, b), stable=order_stable(ballot),
                         both_b=a > .5 and b < .5, both_a=a < .5 and b > .5,
                         eligible=max(p, 1-p) >= threshold, prediction=prediction,
                         change=prediction != row["target"][0]))
    return rows, data


def vote_stats(rows):
    out = {"rows": len(rows), "source_spam": sum(r["target"][0] for r in rows)}
    for field in ("flip", "tie", "both_b", "both_a", "change"):
        out[field] = sum(r[field] for r in rows)
    eligible = [r for r in rows if r["eligible"]]
    for name, cohort in (("mean", eligible),
                         ("same_binary_label", [r for r in eligible if not r["flip"]]),
                         ("strict", [r for r in eligible if r["stable"]])):
        out[name] = dict(count=len(cohort), proposed_changes=sum(r["change"] for r in cohort),
                         public_spam=sum(r["target"][0] for r in cohort),
                         proposed_spam=sum(r["prediction"] for r in cohort))
    return out


def sample_rank(row):
    return hashlib.sha256(("review-audit-42:" + row["id"]).encode()).digest()


def training_sample(rows):
    strata = defaultdict(list)
    for row in rows:
        if row["split"] == "train" and row["eligible"]:
            strata[row["flip"], row["change"]].append(row)
    sample = []
    for (_, change), pool in strata.items():
        sample.extend(sorted(pool, key=sample_rank)[:16 if change else 8])
    return sorted(sample, key=sample_rank)


def content_stats(sample, path):
    with path.open(encoding="utf8", newline="") as stream:
        findings = list(csv.DictReader(stream))
    decisions = {r["id"]: r["assessment"] for r in findings}
    if (set(decisions) != {r["id"] for r in sample} or len(findings) != len(sample)
            or not set(decisions.values()) <= {"ham", "spam", "uncertain"}):
        raise ValueError("Content review does not match the deterministic sample")
    groups = defaultdict(Counter)
    strict_changes = Counter()
    for r in sample:
        label = decisions[r["id"]]
        agrees = label == ("spam" if r["prediction"] else "ham")
        result = "uncertain" if label == "uncertain" else ("supports_vote" if agrees else "opposes_vote")
        group = ("flip" if r["flip"] else "same") + ("_change" if r["change"] else "_confirm")
        groups[group][result] += 1
        if r["change"] and r["stable"]:
            strict_changes[result] += 1
    return dict(strata=dict(groups), strict_changes=strict_changes)


def adaptation_control(data, seed):
    train, support, calibration, sms, hold = (data.rows(k) for k in
        ("train", "video_support", "video_calibration", "test", "video_holdout"))
    for key in ("id", "family"):
        seen = set()
        for split in (train, support, calibration, sms, hold):
            members = {r[key] for r in split}
            if seen & members:
                raise ValueError(f"Control splits overlap on {key}")
            seen.update(members)
    out = {}
    for name, fit_rows in (("sms_only", train), ("with_comments", train + support)):
        model = FastModel.fit(as_messages(fit_rows), seed)
        out[name] = {}
        for split, items in (("test", sms), ("video_holdout", hold)):
            y = np.array([r["target"] for r in items])
            p = model.scores([r["text"] for r in items])
            probs = policy_probabilities(np.column_stack((1-p, p)), [r["sender"] for r in items])
            pred = answers(probs)
            out[name][split] = dict(joint_accuracy=float((pred == y).all(1).mean()),
                                    **metrics(y[:, 0], pred[:, 0]))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/gpu2")
    parser.add_argument("--blind-sample", action="store_true", help="only print training IDs and text")
    args = parser.parse_args()
    cfg = read_json(ROOT / "llm.json")
    rows, data = audit_rows(args.run, cfg["confidence"])
    sample = training_sample(rows)
    if args.blind_sample:
        for row in sample:
            print(row["id"], row["text"])
        return
    stats = {k: vote_stats([r for r in rows if r["split"] == k]) for k in ("train", "feedback")}
    findings = content_stats(sample, ROOT / "reports/reviewer-audit/content-review.csv")
    print(json.dumps(dict(dataset_id=data.id, threshold=cfg["confidence"], splits=stats,
                          total=vote_stats(rows), content_review=findings,
                          word_control=adaptation_control(data, cfg["seed"])), indent=2))


if __name__ == "__main__":
    main()
