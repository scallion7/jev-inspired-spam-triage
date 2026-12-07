import json

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.metrics import f1_score

from ..corpus import LABELS
from ..io import write_csv
from .data import PERMUTATIONS, ROUTES, STANDARD, route_label


def temperature(z, y):
    def nll(log_t):
        return -log_softmax(z / np.exp(log_t), axis=1)[np.arange(len(y)), y].mean()
    fit = minimize_scalar(nll, bounds=(np.log(.2), np.log(5.)), method="bounded")
    return float(np.exp(fit.x))


def temperatures(scores, labels):
    y = np.asarray(labels, dtype=int)
    return [temperature(scores[:, :2], y[:, 0]), temperature(scores[:, 2:], y[:, 1])]


def rule_temperature(ledger):
    valid = [r for r in ledger if r["split"] == "validation"]
    probs = np.array([[float(r["teacher_ham"]), float(r["teacher_spam"])] for r in valid])
    labels = [LABELS.index(r["final_label"] if r["status"] == "adjudicated" else r["original"]) for r in valid]
    return temperature(np.log(probs.clip(1e-15, 1)), labels)


def rule_predictions(cases, ledger_by_id, temp):
    raw = [[float(ledger_by_id[c["id"]][k]) for k in ("teacher_ham","teacher_spam")] for c in cases]
    risk = softmax(np.log(np.clip(raw, 1e-15, 1)) / temp, axis=1)
    return policy_probabilities(risk, [case["sender"] for case in cases])


def policy_probabilities(risk, senders):
    if len(risk) != len(senders):
        raise ValueError("Expected one risk distribution per sender")
    routes = np.zeros((len(risk), 3))
    for i, sender in enumerate(senders):
        ham_route, spam_route = route_label(0, sender), route_label(1, sender)
        if ham_route == spam_route:
            routes[i, ham_route] = 1.
        else:
            routes[i, ham_route], routes[i, spam_route] = risk[i]
    return np.column_stack((risk, routes))


def probabilities(scores, temps):
    return np.column_stack((softmax(scores[:, :2] / temps[0], axis=1), softmax(scores[:, 2:] / temps[1], axis=1)))


def answers(probs):
    return np.column_stack((probs[:, :2].argmax(1), probs[:, 2:].argmax(1)))


def ece(confidence, correct, bins=10):
    bucket = np.minimum((confidence * bins).astype(int), bins - 1)
    return sum(float(mask.mean() * abs(correct[mask].mean() - confidence[mask].mean()))
               for i in range(bins) if (mask := bucket == i).any())


def summarize(labels, predictions):
    base, *changed = predictions
    y, pred = np.asarray(labels), answers(base)
    correct = pred == y
    confidence = np.column_stack((base[:, :2].max(1), base[:, 2:].max(1)))
    delta = np.stack([answers(p) != pred for p in changed]) if changed else None
    return dict(records=len(y), risk_accuracy=float(correct[:, 0].mean()), route_accuracy=float(correct[:, 1].mean()),
                risk_f1=float(f1_score(y[:, 0], pred[:, 0], zero_division=0)),
                route_macro_f1=float(f1_score(y[:, 1], pred[:, 1], labels=[0,1,2], average="macro", zero_division=0)),
                question_accuracy=float(correct.mean()), joint_accuracy=float(correct.all(1).mean()),
                ece=ece(confidence.ravel(), correct.ravel()), risk_ece=ece(confidence[:, 0], correct[:, 0]),
                route_ece=ece(confidence[:, 1], correct[:, 1]),
                flip=None if delta is None else float(delta.mean()),
                any_record_flip=None if delta is None else float(delta.any(axis=(0,2)).mean()))


def quantization_diff(reference, candidate, labels):
    p, q = reference.clip(1e-15, 1), candidate.clip(1e-15, 1)
    a, b = answers(p), answers(q)
    return dict(question_agreement=float((a == b).mean()), record_agreement=float((a == b).all(1).mean()),
                mean_kl_fp32_to_int8=float((p * np.log(p/q)).sum(1).mean() / 2),
                changed_records=int((a != b).any(1).sum()),
                joint_accuracy_delta=float(((b == labels).all(1)).mean() - ((a == labels).all(1)).mean()))


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def comparison(cases, imported):
    ids = [r["id"] for r in cases]
    expected = set(ids)
    values = {}
    for row in imported:
        key = (row["id"], row["order"])
        if key in values or key[0] not in expected or key[1] not in range(1 + len(PERMUTATIONS)):
            raise ValueError("Unknown or duplicated prediction ID/order")
        entry = []
        for field, names in (("risk", LABELS), ("route", ROUTES)):
            if set(row[field]) != set(names):
                raise ValueError("Candidate names do not match the frozen schema")
            probs = [float(row[field][name]) for name in names]
            if not all(np.isfinite(probs)) or min(probs) < 0 or not np.isclose(sum(probs), 1., atol=1e-6, rtol=0):
                raise ValueError("Invalid probability distribution")
            entry.extend(probs)
        values[key] = entry
    orders = sorted({k[1] for k in values})
    if orders not in ([0], list(range(1 + len(PERMUTATIONS)))) or len(values) != len(ids) * len(orders):
        raise ValueError("All held-out IDs and all submitted orders must be present")
    arrays = [np.array([values[(i, order)] for i in ids]) for order in orders]
    return summarize([r["target"] for r in cases], arrays)


def export_errors(cases, predictions, threshold, path):
    canonical = {row["id"]: row for row in predictions if row["order"] == 0}
    errors = []
    for case in cases:
        for target, (question, choices) in zip(case["target"], (("risk", LABELS), ("route", ROUTES))):
            scores = canonical[case["id"]][question]
            choice = max(choices, key=scores.get)
            if choice != choices[target]:
                errors.append(dict(id=case["id"], question=question, reference=choices[target], predicted=choice,
                                   confidence=scores[choice], high_confidence=scores[choice] >= threshold,
                                   sender=case["sender"], text=case["text"]))
    errors.sort(key=lambda r: (-r["confidence"], r["id"], r["question"]))
    fields = ("id", "question", "reference", "predicted", "confidence", "high_confidence", "sender", "text")
    write_csv(path, fields, errors)


def prediction_rows(states, outputs):
    for order, array in enumerate(outputs):
        for s, p in zip(states, array):
            yield dict(id=s.id, order=order, risk=dict(zip(LABELS, p[:2])), route=dict(zip(ROUTES, p[2:])))


def option_names(order=STANDARD):
    choices = LABELS + ROUTES
    return [[choices[i] for i in group] for group in order]
