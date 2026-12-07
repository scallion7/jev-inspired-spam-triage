import csv
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from .corpus import LABELS, slice_names
from .fast import FastModel
from .io import write_csv


def review_queue(rows, base, limit):
    scores = base.scores([r.text for r in rows])
    # Selection uses predictions only. The corpus label is revealed after selection.
    ordered = sorted(zip(rows, scores), key=lambda item: (abs(item[1] - .5), item[0].id))
    return ordered[:limit]


def export_queue(queue, path: Path):
    fields = ("id", "text", "v0_label", "v0_score", "review_label")
    write_csv(path, fields, (
        dict(id=row.id, text=row.text, v0_label=LABELS[int(score >= .5)],
             v0_score=f"{score:.6f}", review_label="") for row, score in queue))


def review_labels(queue, path=None):
    allowed = {row.id: row.label for row, _ in queue}
    if path is None:
        return allowed
    labels, seen = {}, set()
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"id", "review_label"} <= set(reader.fieldnames or []):
            raise ValueError("Review CSV requires id and review_label columns")
        for item in reader:
            key = item["id"]
            if key not in allowed or key in seen:
                raise ValueError(f"Duplicate or out-of-queue review ID: {key}")
            seen.add(key)
            label = (item["review_label"] or "").strip().lower()
            if not label:
                continue
            if label not in LABELS:
                raise ValueError(f"Invalid review label for {key}: {label}")
            labels[key] = LABELS.index(label)
    if not labels:
        raise ValueError("Enter at least one ham/spam review label")
    return labels


def audit(queue, labels):
    result = []
    for row, score in queue:
        if row.id not in labels:
            continue
        actual, predicted = labels[row.id], int(score >= .5)
        outcome = (("TN", "FP"), ("FN", "TP"))[actual][predicted]
        result.append(dict(id=row.id, v0_score=float(score), prediction=LABELS[predicted],
                           review_label=LABELS[actual], outcome=outcome,
                           slices="|".join(slice_names(row.text))))
    return result


def feedback_round(train, pool, base, cfg, review_file=None):
    queue = review_queue(pool, base, cfg["review_size"])
    labels = review_labels(queue, review_file)
    active = [(replace(row, label=labels[row.id]), score) for row, score in queue if row.id in labels]
    rng = np.random.default_rng(cfg["seed"])
    random_rows = [pool[i] for i in rng.choice(len(pool), size=len(active), replace=False)]
    random_batch = list(zip(random_rows, base.scores([row.text for row in random_rows])))
    models = {"v0": base}
    for name, batch in (("random", random_batch), ("feedback", active)):
        additions = [row for row, _ in batch]
        weights = [1.] * len(train) + [
            cfg["error_weight"] if (score >= .5) != row.label else 1. for row, score in batch]
        models[name] = FastModel.fit(train + additions, cfg["seed"], weights)
    active_log = audit(queue, labels)
    random_log = audit(random_batch, {row.id: row.label for row in random_rows})
    info = dict(source="review_csv" if review_file else "uci_label_replay",
                pool=len(pool), queued=len(queue), reviewed=len(active), random_reviewed=len(random_rows),
                active_outcomes=dict(Counter(r["outcome"] for r in active_log)),
                random_outcomes=dict(Counter(r["outcome"] for r in random_log)))
    info["random_ledger"] = "feedback-random.csv"
    return models, queue, active_log, random_log, info
