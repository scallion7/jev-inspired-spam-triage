"""CPU replay of anomaly ranking, operating points and family-disjoint ExAIS adaptation."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import jensenshannon
from sklearn.metrics import average_precision_score, roc_auc_score

from ..decision.evaluation import read_jsonl
from ..decision.revision_data import fingerprint
from ..fast import FastModel
from ..io import read_json, write_json
from ..metrics import metrics, paired_delta
from ..routing import routed_indices
from .data import Dataset, as_messages, digest, labelled, model_record
from .evaluate import canonical
from .labels import load_ledger
from .validation import choose_budget, external_sms

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/gpu2"
RESULT = ROOT / "reports/reviewer-audit/robustness.json"
DOMAINS = {"test": "validation", "video_holdout": "video_calibration"}
CAPS = (.01, .05)


def result_path(run):
    return RESULT if run.resolve() == RUN else run / "robustness.json"


def risk_inputs(rows, scores):
    y = np.asarray([r["target"][0] for r in rows])
    p = np.asarray(scores, dtype=float)
    if (p.shape != y.shape or not np.all((0 <= p) & (p <= 1)) or set(y) != {0, 1}):
        raise ValueError("Need two risk classes and one valid spam probability per case")
    return y, p


def rates(y, p, cut):
    # Match the decision head's first-label tie break (equal scores go to ham).
    m = metrics(y, p > cut)
    return dict(fp=m["fp"], fn=m["fn"], fpr=m["fp"] / (m["fp"] + m["tn"]), recall=m["recall"])


def calibrate(rows, scores, caps=CAPS):
    """Choose the least restrictive strict cutoff meeting each empirical dev FPR cap."""
    y, p = risk_inputs(rows, scores)
    negatives = np.sort(p[y == 0])[::-1]
    points = []
    for cap in caps:
        if not 0 <= cap < 1:
            raise ValueError("FPR cap must be in [0,1)")
        allowed = int(Fraction(str(cap)) * len(negatives))
        cut = float(negatives[allowed])
        points.append(dict(cap=cap, cut=cut, **rates(y, p, cut)))
    return dict(n=len(rows), negatives=len(negatives), points=points)


def locked_rates(rows, scores, calibration):
    y, p = risk_inputs(rows, scores)
    return [dict(cap=c["cap"], **rates(y, p, c["cut"])) for c in calibration["points"]]


def ranking(rows, scores, confidence):
    y, p = risk_inputs(rows, scores)
    pred = p > .5
    high = np.maximum(p, 1 - p) >= confidence
    fp = high & pred & (y == 0)
    fn = high & ~pred & (y == 1)
    return dict(n=len(y), positives=int(y.sum()), average_precision=float(average_precision_score(y, p)),
                roc_auc=float(roc_auc_score(y, p)), f1=metrics(y, pred)["f1"], **rates(y, p, .5),
                high_confidence=dict(n=int(high.sum()), fp=int(fp.sum()), fn=int(fn.sum())))


def target_split(rows, seed, support=256, calibration=512):
    """Select one support label per family by hash, purging its siblings. No labels used."""
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate target ID")
    groups = {}
    for r in sorted(rows, key=lambda r: r["id"]):
        groups.setdefault(r["family"], []).append(r)
    keys = sorted(groups, key=lambda k: digest([seed, "exais", k]))
    if min(support, calibration) < 1 or len(keys) <= support + calibration:
        raise ValueError("Insufficient disjoint support, calibration or holdout families")

    def by_id(families):
        return sorted((r for k in families for r in groups[k]), key=lambda r: r["id"])

    return ([groups[k][0] for k in keys[:support]], by_id(keys[support:support + calibration]),
            by_id(keys[support + calibration:]))


def routing(errors, scores, budget, window):
    """Measure fast-error coverage before any expensive model is called."""
    sent = np.zeros(len(scores), dtype=bool)
    for i in range(0, len(scores), window):
        sent[i + routed_indices(scores[i:i + window], .5, budget)] = True
    reached = int(errors[sent].sum())
    counts = dict(sent=int(sent.sum()), errors_reached=reached, errors_left=int(errors.sum()) - reached,
                  perfect_expert_accuracy_ceiling=1 - float((errors & ~sent).mean()))
    return sent, counts


def score(fast, rows):
    return fast.scores([r["text"] for r in rows])


def stress(fast, rows, before, words=12):
    """Simulate delivery of a truncated text field without retraining or tuning."""
    short = [" ".join(r["text"].split()[:words]) for r in rows]
    after = fast.scores(short)
    y, _ = risk_inputs(rows, before)
    a, b = before > .5, after > .5
    return dict(prefix_words=words, truncated=sum(len(r["text"].split()) > words for r in rows),
                fixed=int(((a != y) & (b == y)).sum()), broken=int(((a == y) & (b != y)).sum()),
                f1=metrics(y, b)["f1"], **rates(y, after, .5))


def selected(run, data, stage):
    selection = read_json(run / stage / "selection.json")
    name = selection["selected"]
    meta = model_record(run / name)
    candidates = selection["candidates" if stage == "round-selection" else "validation"]
    if meta["dataset_id"] != data.id or meta["artifact_id"] != candidates[name]["artifact_id"]:
        raise ValueError("Selected model differs from the archived experiment")
    return name, meta


def source_training(run, data, model):
    # Reproduce the fast model from tracked inputs, even without GPU checkpoints.
    public = model["labels_id"] == "public"
    directory = run / ("governance" if (run / "governance").exists() else "labels-strict")
    ledger, labels_id = load_ledger(None if public else directory, data)
    recipe = model["recipe"]

    def admitted(split):
        return labelled(data.rows(split), ledger, label_source=recipe.get("label_source", "governed"))

    groups = dict(sms_train=admitted("train"))
    if model["parent_artifact"] is not None:
        feedback = read_json(run / "feedback/selection.json")
        if feedback["parent_artifact"] != model["parent_artifact"]:
            raise ValueError("Feedback and selected model have different parents")
        pool = {r["id"]: r for r in admitted("feedback")}
        groups["sms_feedback"] = [pool[key] for key in feedback["selected"]]
    if recipe["adapt_comments"]:
        groups["video_support"] = data.rows("video_support")
    records = (dict(id=r["id"], source=s, target=r["target"]) for s, items in groups.items() for r in items)
    encoded = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode()
    if model["labels_id"] != labels_id or hashlib.sha256(encoded).hexdigest() != model["files"]["training-ids.jsonl"]:
        raise ValueError("Reconstructed source labels differ from the archived training IDs")
    return [r for items in groups.values() for r in items]


def expert_replay(run, data, name, meta, confidence, precision="bf16", reference=None):
    folder = run / (name + "-validation")
    path = folder / f"scores-{precision}.json"
    prefix = name if precision == "bf16" else name + "-" + precision
    if precision != "bf16" and not (run / (prefix + "-test")).exists():
        prefix = precision
    dev, counts = read_json(path), read_json(folder / "validation.json")
    checksum = dev.pop("scores_id")
    if (checksum != digest(dev) or dev["precision"] != precision or
            any(report[k] != meta[k] for report in (dev, counts) for k in ("dataset_id", "artifact_id"))):
        raise ValueError("Mismatched expert calibration artifact")
    result = dict(model=name, artifact_id=meta["artifact_id"], calibration_sha256=fingerprint(path))
    for split, dev_split in DOMAINS.items():
        if not meta["recipe"]["adapt_comments"]:
            dev_split = "validation"
        rows = data.rows(dev_split)
        part = dev[dev_split]
        y, p = risk_inputs(rows, part["spam"])
        if (part["ids"] != [r["id"] for r in rows]
                or (precision == "bf16" and any(counts[dev_split][k] != v for k, v in metrics(y, p > .5).items()))):
            raise ValueError("Development scores disagree with the archived validation cohort or decisions")
        calibration = calibrate(rows, p)
        report, test, probs = canonical(run / (prefix + "-" + split), data, split)
        if report["artifact_id"] != meta["artifact_id"] or report["precision"] != dev["precision"]:
            raise ValueError("Held-out expert does not match the calibrated model")
        result[split] = dict(predictions_sha256=report["predictions_sha256"], **ranking(test, probs[:, 1], confidence),
                             calibrated_on=dev_split, calibration=calibration,
                             locked=locked_rates(test, probs[:, 1], calibration))
        if reference is not None:
            result[split]["locked_from_bf16"] = locked_rates(test, probs[:, 1], reference[split]["calibration"])
    return result


def cascade_replay(run, data, name, meta, source, cohorts, fast, confidence):
    folder = run / (name + "-budget")
    report = read_json(folder / "budget.json")
    path = folder / "predictions.jsonl"
    budget, window = report["selected_budget"], report["window"]
    if (report["artifact_id"] != meta["artifact_id"] or report["dataset_id"] != data.id
            or report["external_source"] != source or budget != choose_budget(report["validation_grid"])
            or fingerprint(path) != report["predictions_sha256"]):
        raise ValueError("Inconsistent budget replay inputs")
    saved = read_jsonl(path)
    if len(saved) != sum(map(len, cohorts.values())):
        raise ValueError("Budget replay length mismatch")
    result = dict(model=name, artifact_id=meta["artifact_id"], budget=budget, window=window,
                  predictions_sha256=report["predictions_sha256"])
    for split, rows in cohorts.items():
        archive = [r for r in saved if r["split"] == split]
        p = np.asarray([r["probabilities"][1] for r in archive])
        y, p = risk_inputs(rows, p)
        scores = score(fast, rows)
        sent, coverage = routing((scores > .5) != y, scores, budget, window)
        if ([(r["id"], r["target"]) for r in rows] != [(r["id"], r["target"]) for r in archive]
                or not np.array_equal(sent, [r["routed"] for r in archive])
                or not np.allclose(p[~sent], scores[~sent], rtol=0, atol=1e-9)):
            raise ValueError("Mismatched budget replay cases, selections or fast probabilities")
        result[split] = dict(**ranking(rows, p, confidence), fast_errors=coverage)
    return result


def split_info(rows):
    return dict(rows=len(rows), families=len({r["family"] for r in rows}),
                ordered_ids_sha256=digest([r["id"] for r in rows]))


def study(run, cache, cfg):
    data = Dataset(run / "data")
    name, model = selected(run, data, "round-selection")
    seed = model["recipe"]["seed"]
    confidence = cfg["high_confidence"]
    if not .5 < confidence <= 1:
        raise ValueError("Expected a high confidence cutoff above 0.5")
    train = source_training(run, data, model)
    fast = FastModel.fit(as_messages(train), seed)
    external, source = external_sms(cache, data)
    support, cal, hold = target_split(external, seed)
    evaluation = {s: data.rows(s) for s in DOMAINS}
    evaluation["exais_holdout"] = hold
    development = {s: data.rows(s) for s in DOMAINS.values()}
    development["exais_calibration"] = cal
    for key in ("id", "family"):
        seen = set()
        for group in (train, support, *development.values(), *evaluation.values()):
            keys = {r[key] for r in group}
            if keys & seen:
                raise ValueError(f"Training, calibration and evaluation overlap by {key}")
            seen.update(keys)
    # The historical CPU/GPU study is optional for fresh training runs.
    cascade = None
    budget, window = cfg.get("adaptation_budget", .02), cfg["window"]
    if not 0 <= budget <= 1 or type(window) is not int or window < 1:
        raise ValueError("Invalid adaptation budget or routing window")
    if (run / "ablation-selection/selection.json").exists():
        arm, hard = selected(run, data, "ablation-selection")
        if (run / (arm + "-budget")).exists():
            original = FastModel.fit(as_messages(source_training(run, data, hard)), hard["recipe"]["seed"])
            cascade = cascade_replay(run, data, arm, hard, source,
                                     dict(test=evaluation["test"], exais_received=external), original, confidence)
            budget, window = cascade["budget"], cascade["window"]
    result = dict(dataset_id=data.id, seed=seed, high_confidence=confidence, risk_rule="spam probability > cutoff",
                  default_cut=.5,
                  archive_sha256=source["archive_sha256"], source_training=split_info(train),
                  exais=dict(support=split_info(support), calibration=split_info(cal), holdout=split_info(hold),
                             purged_support_siblings=len(external) - len(support) - len(cal) - len(hold)),
                  expert_bf16=expert_replay(run, data, name, model, confidence), archived_cascade=cascade,
                  fast_routing=dict(strategy="nearest_to_0.5", budget=budget, window=window), fast_adaptation={})
    for precision in ("int4", "fp8"):
        has_test = any((run / (prefix + "-test")).exists() for prefix in (name + "-" + precision, precision))
        if has_test and (run / (name + "-validation") / f"scores-{precision}.json").exists():
            result[f"expert_{precision}"] = expert_replay(run, data, name, model, confidence,
                                                          precision, result["expert_bf16"])
    # No adaptation arm is selected by these results. Compare fixed support sizes.
    baseline = {}
    for size in (0, 64, len(support)):
        current = fast if size == 0 else FastModel.fit(as_messages(train + support[:size]), seed)
        dev_scores = {s: score(current, rows) for s, rows in development.items()}
        points = {s: calibrate(rows, dev_scores[s]) for s, rows in development.items()}
        arm_result = dict(calibration=points)
        for split, rows in evaluation.items():
            scores = score(current, rows)
            y, scores = risk_inputs(rows, scores)
            dev = DOMAINS.get(split, "exais_calibration")
            _, coverage = routing((scores > .5) != y, scores, budget, window)
            details = dict(**ranking(rows, scores, confidence), locked=locked_rates(rows, scores, points[dev]),
                           fast_errors=coverage, truncation=stress(current, rows, scores))
            if split == "exais_holdout":
                details["locked_from_sms"] = locked_rates(rows, scores, points["validation"])
            if size == 0:
                baseline[split] = scores
                hist = [np.histogram(p, bins=10, range=(0, 1))[0] for p in (dev_scores["validation"], scores)]
                details["js_distance_from_sms_dev_base2"] = float(jensenshannon(*hist, base=2.))
            else:
                details["paired_f1_delta_vs_zero"] = paired_delta(
                    y, scores > .5, baseline[split] > .5, [r["family"] for r in rows], seed)
            arm_result[split] = details
        result["fast_adaptation"][str(size)] = arm_result
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, default=RUN, help="pipeline directory with selected BF16 development scores")
    cli.add_argument("--cache", type=Path, default=ROOT / ".cache")
    cli.add_argument("--save", action="store_true", help="update the single canonical robustness report")
    args = cli.parse_args()
    run = args.run.resolve()
    cfg = read_json(run / "config.json" if (run / "config.json").exists() else ROOT / "llm.json")
    result = study(run, args.cache, cfg)
    if args.save:
        write_json(result_path(run), result)
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
