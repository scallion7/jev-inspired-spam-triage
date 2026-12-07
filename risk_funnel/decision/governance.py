import csv
from collections import Counter
from dataclasses import replace

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import make_pipeline

from ..corpus import LABELS
from ..fast import FastModel
from ..io import write_csv
from .data import VERSION


def fit_pair(rows, seed):
    teacher = FastModel.fit(rows, seed)
    reviewer = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                             sublinear_tf=True, min_df=2), ComplementNB(alpha=.3))
    reviewer.fit([r.text for r in rows], [r.label for r in rows])
    return teacher, reviewer


def judge(rows, pair, split, cfg, fold="full_train"):
    teacher, reviewer = pair
    texts = [r.text for r in rows]
    result = []
    for row, p, q in zip(rows, teacher.scores(texts), reviewer.predict_proba(texts)[:, 1]):
        t, h = int(p >= .5), int(q >= .5)
        tc, hc = max(p, 1-p), max(q, 1-q)
        flag = "regular"
        if t != row.label and tc >= cfg["high_confidence"]:
            flag = "high_conflict"
        elif tc < cfg["confidence"]:
            flag = "low_confidence"
        elif t != row.label:
            flag = "proposed_change"
        pending = t != h or min(tc, hc) < cfg["confidence"]
        status = "pending" if pending else ("confirmed" if t == row.label else "relabelled")
        result.append(dict(id=row.id, family=row.family, split=split, fold=fold, policy_version=VERSION, original=LABELS[row.label],
                           teacher_ham=1-p, teacher_spam=p, reviewer_ham=1-q, reviewer_spam=q,
                           flag=flag, status=status, final_label="" if pending else LABELS[t],
                           reviewer="", reason="", rule_note=""))
    return result


def govern(parts, cfg):
    train = parts["train"]
    y, families = [r.label for r in train], [r.family for r in train]
    folds = StratifiedGroupKFold(n_splits=cfg["folds"], shuffle=True, random_state=cfg["seed"])
    ledger = []
    for i, (fit, hold) in enumerate(folds.split(np.zeros(len(y)), y, families)):
        pair = fit_pair([train[j] for j in fit], cfg["seed"])
        ledger.extend(judge([train[j] for j in hold], pair, "train", cfg, i))
    full = fit_pair(train, cfg["seed"])
    for name in ("feedback", "validation", "test"):
        ledger.extend(judge(parts[name], full, name, cfg))
    return sorted(ledger, key=lambda r: (r["split"], r["id"])), full


def needs_arbitration(row):
    return row["status"] == "pending" or (
        row["split"] in ("validation", "test", "external") and row["status"] == "relabelled")


def export_pending(ledger, messages, path):
    fields = ("id", "text", "split", "policy_version", "original", "teacher_spam", "reviewer_spam",
              "flag", "status", "final_label", "review_label", "reviewer", "reason", "rule_note")
    write_csv(path, fields, (
        {**{k: d[k] for k in fields if k in d}, "text": messages[d["id"]].text,
         "review_label": "", "reviewer": "", "reason": ""}
        for d in ledger if needs_arbitration(d)))


def adjudicate(ledger, path, allowed_splits):
    if path is None:
        return
    allowed = {r["id"]: r for r in ledger if needs_arbitration(r) and r["split"] in allowed_splits}
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"id", "split", "policy_version", "review_label", "reviewer", "reason"}
        if not required <= set(reader.fieldnames or []):
            raise ValueError("Adjudication CSV is missing ID, split, policy version, label, reviewer or reason")
        for item in reader:
            label = item["review_label"].strip().lower()
            if not label:
                continue
            key = item["id"]
            if (key not in allowed or key in seen or item["split"] != allowed[key]["split"] or
                    item["policy_version"] != VERSION or label not in LABELS or
                    not item["reviewer"].strip() or not item["reason"].strip()):
                raise ValueError(f"Invalid, duplicate, out-of-scope or unreasoned adjudication: {key}")
            seen.add(key)
            allowed[key].update(status="adjudicated", final_label=label,
                                reviewer=item["reviewer"].strip(), reason=item["reason"].strip(),
                                rule_note=(item.get("rule_note") or "").strip())


def accepted(rows, by_id):
    return [replace(r, label=LABELS.index(by_id[r.id]["final_label"]))
            for r in rows if by_id[r.id]["final_label"]]


def evaluation_labels(rows, by_id):
    # Only an explicit adjudication can change a source label used to measure errors.
    return [replace(r, label=LABELS.index(by_id[r.id]["final_label"])) if by_id[r.id]["status"] == "adjudicated"
            else r for r in rows]


def counts(ledger):
    return {name: dict(Counter(r["status"] for r in ledger if r["split"] == name))
            for name in sorted({r["split"] for r in ledger})}
