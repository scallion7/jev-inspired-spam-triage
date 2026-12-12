"""CPU-only fast-path adaptation using archived or live feedback and a development-only promotion gate."""
import argparse
import math
import os
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from ..decision.evaluation import read_jsonl, write_jsonl
from ..fast import FastModel
from ..io import read_json, write_json
from ..metrics import metrics
from .data import Dataset, digest, labelled, manifest_for, output_directory
from .events import incoming_rows
from .feedback import disjoint, seal_shared
from .labels import load_ledger


def adapt(model, rows, penalty):
    """Fit a logistic correction on active terms. Preserve IDF, bias and every inactive coefficient."""
    if not math.isfinite(penalty) or penalty <= 0:
        raise ValueError("Expected a finite positive penalty")
    if not rows:
        return model, [], 0
    x = model.vectorizer.transform([r["text"] for r in rows])
    keep = x.getnnz(axis=1) > 0
    retained = [r for r, ok in zip(rows, keep, strict=True) if ok]
    if not retained:
        return model, [], 0
    active = np.unique(x.indices)
    matrix = x[keep][:, active]
    base = matrix @ model.coefficients[active] + model.bias
    y = np.array([r["target"][0] for r in retained])

    def objective(delta):
        z = base + matrix @ delta
        loss = np.sum(np.logaddexp(0., z) - y * z) + .5 * penalty * (delta @ delta)
        gradient = matrix.T @ (expit(z) - y) + penalty * delta
        return loss, gradient

    fit = minimize(objective, np.zeros(len(active)), jac=True, method="L-BFGS-B")
    if not fit.success or not np.isfinite(fit.x).all():
        raise RuntimeError(f"Fast update optimizer failed: {fit.message}")
    coefficients = model.coefficients.copy()
    coefficients[active] += fit.x
    return FastModel(model.vectorizer, coefficients, model.bias), retained, len(active)


def validate(before, after, development, cut):
    """Require strictly fewer errors overall and no FP or FN count increase on either domain."""
    results = {}
    for name, rows in development.items():
        y = np.array([r["target"][0] for r in rows])
        if set(y) != {0, 1}:
            raise ValueError("Validation requires both risk classes in each domain")
        texts = [r["text"] for r in rows]
        p, q = before.scores(texts) >= cut, after.scores(texts) >= cut
        results[name] = dict(before=metrics(y, p), after=metrics(y, q),
                             fixed=int(((p != y) & (q == y)).sum()),
                             regressed=int(((p == y) & (q != y)).sum()))
    delta = [r["after"][k] - r["before"][k] for r in results.values() for k in ("fp", "fn")]
    return results, all(d <= 0 for d in delta) and any(d < 0 for d in delta)


def save_candidate(work, args, meta, training, used, model, active, settings):
    dest = work / "model"
    dest.mkdir()
    model.save(dest / "fast")
    (dest / "fast" / "vocabulary.json").unlink()
    extra = [dict(id=r["id"], target=r["target"], source="fast_feedback") for r in used]
    write_jsonl(dest / "training-ids.jsonl", training + extra)
    sizes = meta["sizes"].copy()
    sizes["fast_feedback"] = sizes.get("fast_feedback", 0) + len(extra)
    info = {k: meta[k] for k in ("dataset_id", "base", "labels_id", "max_tokens", "recipe",
                                 "temperatures", "parameters")}
    info.update(parent_artifact=meta["artifact_id"], expert_artifact=meta.get("expert_artifact", meta["artifact_id"]),
                update="proximal_fast", sizes=sizes, trainable_parameters=active,
                cohort_sha256=settings["cohort_sha256"], penalty=settings["penalty"])
    shared = ("head.safetensors", "adapter", "tokenizer", "fast/vocabulary.json")
    seal_shared(dest, args.out / "model", args.model, shared, info)
    return read_json(dest / "model.json")["artifact_id"]


def feedback_rows(args, data, meta):
    if args.incoming is not None:
        return incoming_rows(args.incoming, data, meta)
    ledger, label_id = load_ledger(args.governance, data)
    if ledger is None or meta["parent_artifact"] is not None or label_id != meta["labels_id"]:
        raise ValueError("Archived feedback requires a matching first-round model and governed labels")
    feedback = data.rows("feedback")
    original = {r["id"]: r["target"] for r in feedback}
    admitted = labelled(feedback, ledger, label_source=meta["recipe"].get("label_source", "governed"),
                        soft_supervision=False)
    return [dict(r, source_target=original[r["id"]]) for r in admitted]


def run(args):
    if not 0 < args.fast_cut < 1:
        raise ValueError("Fast threshold must be between zero and one")
    data, meta = Dataset(args.data), manifest_for(args.model)
    if data.id != meta["dataset_id"]:
        raise ValueError("Mismatched dataset and model")
    rows = feedback_rows(args, data, meta)
    training = read_jsonl(args.model / "training-ids.jsonl")
    prior = {r["id"] for r in training}
    if len(prior) != len(training) or prior.intersection(r["id"] for r in rows):
        raise ValueError("Repeated training IDs or previously used feedback")
    initial = os.path.relpath(args.model, args.out)
    settings = dict(dataset_id=data.id, parent_artifact=meta["artifact_id"], initial=initial,
                    labels_id=meta["labels_id"], source="live_events" if args.incoming else "archived_feedback",
                    cohort_sha256=digest(rows), penalty=args.penalty, fast_cut=args.fast_cut,
                    gate="No domain may increase FP or FN. At least one count must decrease.")
    if args.out.exists():
        saved = read_json(args.out / "selection.json")
        if (saved.pop("selection_id") != digest(saved) or saved["settings"] != settings
                or manifest_for(args.out / saved["selected"])["artifact_id"] != saved["artifact_id"]):
            raise ValueError("Existing fast update differs from the requested experiment")
        return saved

    dev = {"validation": data.rows("validation")}
    if meta["recipe"]["adapt_comments"]:
        dev["video_calibration"] = data.rows("video_calibration")
    disjoint(*dev.values(), rows)
    fast = FastModel.load(args.model / "fast")
    candidate, used, active = adapt(fast, rows, args.penalty)
    report, accepted = validate(fast, candidate, dev, args.fast_cut)
    # Source decisions and published labels are diagnostics. Training uses the admitted targets.
    if args.incoming is not None:
        disagreements = {name: sum(r["source_target"] != r["target"] for r in rows if r["routed"] == routed)
                         for name, routed in (("served_fast", False), ("served_expert", True))}
    else:
        disagreements = dict(archived_label=sum(r["source_target"] != r["target"] for r in rows))
    if rows:
        scores = fast.scores([r["text"] for r in rows])
        disagreements["fast_replay"] = int(np.sum((scores >= args.fast_cut) != [r["target"][0] for r in rows]))
    else:
        disagreements["fast_replay"] = 0
    increased = [f"{part}.{k}" for part, stats in report.items() for k in ("fp", "fn")
                 if stats["after"][k] > stats["before"][k]]
    result = dict(settings=settings, admitted=len(rows), used=len(used), no_known_features=len(rows) - len(used),
                  increased=increased,
                  disagreements=disagreements, active_features=active, development=report, accepted=accepted,
                  selected=initial, artifact_id=meta["artifact_id"])
    with output_directory(args.out) as work:
        if accepted:
            key = save_candidate(work, args, meta, training, used, candidate, active, settings)
            result.update(selected="model", artifact_id=key)
        write_json(work / "selection.json", dict(result, selection_id=digest(result)))
    return result


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "model", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--governance", type=Path, help="ledger for the archived feedback split")
    source.add_argument("--incoming", type=Path, help="verified live event feedback.json")
    cli.add_argument("--fast-cut", type=float, default=.5, help="fixed fast classifier threshold for validation")
    cli.add_argument("--penalty", type=float, default=.2, help="L2 penalty on the coefficient change")
    args = cli.parse_args(argv)
    result = run(args)
    print(f"Admitted {result['admitted']}, used {result['used']}, selected {args.out / result['selected']}")


if __name__ == "__main__":
    main()
