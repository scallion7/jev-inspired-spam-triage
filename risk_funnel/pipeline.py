import hashlib
import importlib.metadata
import platform
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.metrics import average_precision_score

from .assets import DATA_SHA, MODEL, REVISION
from .corpus import LABELS, slice_names
from .expert import Expert
from .fast import FastModel
from .feedback import feedback_round
from .io import write_csv, write_json
from .metrics import best_threshold, metrics, paired_delta
from .routing import Policy, benchmark, budget_name


def split_evidence(parts, out):
    family_owner = {}
    summary, assignments = {}, []
    for name, rows in parts.items():
        for row in rows:
            if family_owner.setdefault(row.family, name) != name:
                raise ValueError(f"Template family present in multiple splits: {row.family}")
            assignments.append(dict(id=row.id, family=row.family, split=name, label=LABELS[row.label]))
        summary[name] = dict(n=len(rows), spam=sum(r.label for r in rows), families=len({r.family for r in rows}))
    if len(assignments) != len({r["id"] for r in assignments}):
        raise ValueError("Repeated message ID in split manifest")
    path = out / "splits.csv"
    write_csv(path, ("id", "family", "split", "label"), assignments)
    return summary, hashlib.sha256(path.read_bytes()).hexdigest()


def measured_models(models, rows):
    y = [r.label for r in rows]
    scores = {name: model.scores([r.text for r in rows]) for name, model in models.items()}
    stats = {name: dict(**metrics(y, prob >= .5), average_precision=float(average_precision_score(y, prob)))
             for name, prob in scores.items()}
    return stats, scores


def run_experiment(parts, cleaning, pretrained: Path, cfg, out: Path, review_file=None):
    from .report import render

    summary, split_sha = split_evidence(parts, out)
    train, pool, valid = (parts[k] for k in ("train", "feedback", "validation"))
    seed = cfg["seed"]
    base = FastModel.fit(train, seed)
    models, queue, audit, random_audit, feedback = feedback_round(train, pool, base, cfg, review_file)
    # Keep one feedback ledger. Only legacy imports can omit an item from the sample.
    if len(audit) != len(queue):
        used = {r["id"] for r in audit}
        feedback["unused_ids"] = [r.id for r, _ in queue if r.id not in used]
    write_csv(out / "feedback.csv", ("id", "v0_score", "prediction", "review_label", "outcome", "slices"), audit)
    write_csv(out / "feedback-random.csv", audit[0].keys(), random_audit)
    print(f"Training on {len(train)} rows, reviewed {feedback['reviewed']} of {len(pool)} feedback rows.", flush=True)

    started = perf_counter()
    expert, history = Expert.fit(train, pretrained, cfg)
    expert_seconds = perf_counter() - started
    valid_stats, valid_scores = measured_models(models, valid)
    # Promotion is decided at the shared .50 threshold before tuning the operating point.
    chosen = "feedback" if valid_stats["feedback"]["f1"] > valid_stats["v0"]["f1"] else "v0"
    fast = models[chosen]
    vy = [r.label for r in valid]
    expert_valid = expert.scores([r.text for r in valid])
    fast_cut = best_threshold(vy, valid_scores[chosen])
    expert_cut = best_threshold(vy, expert_valid)
    policies = {budget_name(cap): Policy(fast_cut, expert_cut, cfg["window"], cap) for cap in cfg["budgets"]}
    policies["expert_only"] = Policy(fast_cut, expert_cut, cfg["window"], 1., expert_only=True)
    primary = budget_name(cfg["primary_budget"])
    frozen = dict(fast_version=chosen, primary=primary, policies={k: asdict(v) for k, v in policies.items()})
    write_json(out / "policy.json", frozen)
    write_json(out / "config.json", cfg)
    fast.save(out / "fast")
    expert.save(out / "expert")
    write_csv(out / "validation.csv", ("id", "label", "v0", "random", "feedback", "expert"),
              (dict(id=r.id, label=r.label, expert=expert_valid[i],
                    **{k: s[i] for k, s in valid_scores.items()}) for i, r in enumerate(valid)))
    print(f"Frozen on validation: fast={chosen}, thresholds={fast_cut:.3f}/{expert_cut:.3f}. Evaluating test.", flush=True)

    test = parts["test"]
    ty = np.array([r.label for r in test])
    families = [r.family for r in test]
    ablation, scores = measured_models(models, test)
    results, outputs = benchmark(test, [r.text for r in valid], fast, expert, policies, cfg)
    pred, routed, primary_score = outputs[primary]
    comparisons = dict(
        feedback_vs_v0=paired_delta(ty, scores["feedback"] >= .5, scores["v0"] >= .5, families, seed),
        feedback_vs_random=paired_delta(ty, scores["feedback"] >= .5, scores["random"] >= .5, families, seed),
        primary_vs_expert=paired_delta(ty, pred, outputs["expert_only"][0], families, seed),
        primary_vs_fast=paired_delta(ty, pred, outputs[budget_name(0)][0], families, seed))
    slices = {}
    tags = [slice_names(r.text) for r in test]
    for name in sorted({tag for row_tags in tags for tag in row_tags}):
        mask = np.array([name in row_tags for row_tags in tags])
        item = metrics(ty[mask], pred[mask])
        if not item["positives"]:
            item["recall"] = None
        if not item["tp"] + item["fp"]:
            item["precision"] = None
        if item["precision"] is None and item["recall"] is None:
            item["f1"] = None
        slices[name] = item

    audit_rows, errors = [], []
    for i, row in enumerate(test):
        stage = "expert" if routed[i] else "fast"
        line = dict(id=row.id, family=row.family, label=row.label, primary_stage=stage,
                    primary_score=float(primary_score[i]), **{name: int(v[0][i]) for name, v in outputs.items()},
                    **{f"{name}_at_050": int(s[i] >= .5) for name, s in scores.items()})
        audit_rows.append(line)
        if pred[i] != row.label:
            errors.append(dict(id=row.id, text=row.text, actual=LABELS[row.label], prediction=LABELS[pred[i]],
                               score=float(primary_score[i]), stage=stage, slices="|".join(tags[i])))
    write_csv(out / "test_predictions.csv", audit_rows[0].keys(), audit_rows)
    write_csv(out / "test_errors.csv", ("id", "text", "actual", "prediction", "score", "stage", "slices"), errors)
    report = dict(
        config=cfg, dataset_sha256=DATA_SHA, pretrained=dict(model=MODEL, revision=REVISION),
        cleaning=cleaning, splits=summary, split_manifest_sha256=split_sha, feedback=feedback,
        validation_at_050=valid_stats, ablation_at_050=ablation, policy=frozen, funnel=results,
        paired_f1=comparisons, slices=slices, expert_history=history, expert_train_seconds=expert_seconds,
        environment=dict(python=platform.python_version(), os=platform.system(), machine=platform.machine(),
                         versions={name: importlib.metadata.version(name) for name in
                                   ("numpy", "scikit-learn", "scipy", "torch", "transformers", "tokenizers", "safetensors")}))
    report_dir = out / "report"
    report_dir.mkdir()
    write_json(report_dir / "metrics.json", report)
    render(report, report_dir)
    return report
