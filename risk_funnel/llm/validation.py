"""Model and traffic selection on development data, with an independent SMS confirmation."""
import csv
import io
from statistics import median
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from ..assets import verified_file
from ..corpus import clean, template_families
from ..decision.evaluation import answers, probabilities, write_jsonl
from ..decision.revision_data import fingerprint
from ..fast import FastModel
from ..io import read_json, write_json
from ..metrics import metrics
from .data import Dataset, case, digest, model_record, output_directory
from .evaluate import cascade

EXAIS_SOURCE = ("https://raw.githubusercontent.com/AbayomiAlli/SMS-Spam-Dataset/"
                "228408132fe5ab4edd884e8111c693bc1eabe385/ExAIS_SMS%20Spam%20Dataset.zip")
EXAIS_SHA = "5911f5bb8ec6a6bf29068de1a44f27cad660d2334a446f2e3cf11220d8bdf222"


def external_sms(cache, data):
    archive = verified_file(cache / "exais-sms.zip", EXAIS_SOURCE, EXAIS_SHA)
    lines, total = [], 0
    with ZipFile(archive) as source:
        for name in sorted(n for n in source.namelist() if n.lower().endswith(".csv")):
            with source.open(name) as raw:
                for row in csv.reader(io.TextIOWrapper(raw, encoding="utf-8-sig", newline="")):
                    total += 1
                    if len(row) < 8 or row[0].strip().lower() != "sms":
                        raise ValueError(f"Unexpected ExAIS record schema in {name}")
                    if row[1].strip().lower() != "receive":
                        continue
                    fields = row[7:]
                    while fields and not fields[-1]:
                        fields.pop()
                    lines.append(row[6].strip().lower() + "\t" + ",".join(fields))
    rows, audit = clean(lines)
    reserved = [r["text"] for s in ("train", "feedback", "validation", "test", "external") for r in data.rows(s)]
    families = template_families(reserved + [r.text for r in rows])
    old = set(families[:len(reserved)])
    held = [case(r) for r, family in zip(rows, families[len(reserved):], strict=True) if family not in old]
    audit.update(source=EXAIS_SOURCE, archive_sha256=EXAIS_SHA, archive_rows=total, received_rows=len(lines),
                 excluded_overlap=len(rows) - len(held), retained=len(held), retained_spam=sum(r["target"][0] for r in held),
                 ordered_ids_sha256=digest([r["id"] for r in held]))
    return held, audit


def quality(rows, probs):
    target = np.asarray([r["target"] for r in rows])
    predicted = answers(probs)
    return dict(**metrics(target[:, 0], predicted[:, 0]),
                joint_accuracy=float(np.all(target == predicted, axis=1).mean()))


def development_runtime(args, *, require_comments=False):
    from .model import Runtime, manifest_for
    data = Dataset(args.data)
    model = manifest_for(args.model)
    if model["dataset_id"] != data.id or (require_comments and not model["recipe"]["adapt_comments"]):
        raise ValueError("Checkpoint does not match the requested development cohort")
    return data, Runtime(args.model, manifest=model)


def validate(args, cfg):
    data, runtime = development_runtime(args)
    result = dict(dataset_id=data.id, artifact_id=runtime.meta["artifact_id"])
    with output_directory(args.out) as out:
        splits = [("validation", "sms")]
        if runtime.meta["recipe"]["adapt_comments"]:
            splits.append(("video_calibration", "comments"))
        for split, domain in splits:
            rows = data.rows(split)
            scores = runtime.scores(rows, cfg["eval_batch_size"])
            result[split] = quality(rows, probabilities(scores, runtime.meta["temperatures"][domain]))
        write_json(out / "validation.json", result)


def development_score(report):
    sms = report["validation"]
    if "video_calibration" not in report:
        return 1 - sms["joint_accuracy"], sms["joint_accuracy"]
    video = report["video_calibration"]
    if sms["tn"] + sms["fp"] == 0 or video["tp"] + video["fn"] == 0:
        raise ValueError("Dual-domain selection requires normal SMS and spam comments")
    error = (sms["fp"] / (sms["tn"] + sms["fp"]) + video["fn"] / (video["tp"] + video["fn"])) / 2
    return error, (sms["joint_accuracy"] + video["joint_accuracy"]) / 2


def select_round(args):
    data = Dataset(args.data)
    first = model_record(args.first)
    adapted = first["recipe"]["adapt_comments"]
    counts_by_split = {}
    for split in (("validation", "video_calibration") if adapted else ("validation",)):
        rows = data.rows(split)
        counts_by_split[split] = len(rows), sum(r["target"][0] for r in rows)
    candidates = {}
    paths = [args.first] if args.retrained is None else [args.first, args.retrained]
    for path in paths:
        model = first if path == args.first else model_record(path)
        report = read_json(path.with_name(path.name + "-validation") / "validation.json")
        expected_parent = None if not candidates else first["artifact_id"]
        if (model["parent_artifact"] != expected_parent or model["recipe"] != first["recipe"]
                or model["base"] != first["base"] or model["labels_id"] != first["labels_id"]
                or model["dataset_id"] != data.id or report["dataset_id"] != data.id
                or report["artifact_id"] != model["artifact_id"] or path.name in candidates):
            raise ValueError(f"Round or validation report does not match: {path}")
        if ("video_calibration" in report) != adapted:
            raise ValueError(f"Validation domains do not match training: {path}")
        for split, (size, positives) in counts_by_split.items():
            counts = report[split]
            if (any(type(counts[k]) is not int or counts[k] < 0 for k in ("tp", "fn", "tn", "fp"))
                    or not 0 <= counts["joint_accuracy"] <= 1 or counts["n"] != size
                    or counts["tp"] + counts["fn"] != positives or counts["tn"] + counts["fp"] != size - positives):
                raise ValueError(f"Validation counts do not match {split}")
        error, joint = development_score(report)
        candidates[path.name] = dict(artifact_id=model["artifact_id"], error_rate=error, joint_accuracy=joint)
    # Insertion order gives round one precedence on an exact tie.
    chosen = min(candidates, key=lambda k: (candidates[k]["error_rate"], -candidates[k]["joint_accuracy"]))
    decision = dict(dataset_id=data.id, selected=chosen, candidates=candidates,
                    criterion="mean_sms_fpr_comment_fnr" if adapted else "sms_joint_error")
    if args.out.exists():
        if read_json(args.out / "selection.json") != decision:
            raise ValueError("Existing round selection differs from the development results")
    else:
        with output_directory(args.out) as out:
            write_json(out / "selection.json", decision)
    return chosen


def choose_budget(grid):
    # Highest joint accuracy, then the smallest configured traffic allowance.
    return min(grid, key=lambda x: (-x["joint_accuracy"], x["budget"]))["budget"]


def budget_study(args, cfg):
    import torch
    data, runtime = development_runtime(args, require_comments=True)
    fast = FastModel.load(args.model / "fast")
    temp = runtime.meta["temperatures"]["sms"]
    val = data.rows("validation")
    with output_directory(args.out) as out:
        grid = []
        for budget in cfg["budgets"]:
            probs, count = cascade(val, fast, runtime, temp, cfg, budget)
            grid.append(dict(budget=budget, llm_rows=count, **quality(val, probs)))
        selected = choose_budget(grid)
        # Holdout outcomes are accessed only after the budget is fixed.
        fresh, source = external_sms(args.cache, data)
        cohorts = {"test": data.rows("test"), "exais_received": fresh}
        budgets = sorted({0., float(selected), 1.})
        result = dict(dataset_id=data.id, artifact_id=runtime.meta["artifact_id"], selected_budget=selected,
                      validation_grid=grid, external_source=source, window=cfg["window"],
                      batch_size=cfg["eval_batch_size"], timing_repeats=cfg["timing_repeats"], precision="bf16",
                      device=torch.cuda.get_device_name(runtime.device), cuda=torch.version.cuda,
                      host_backed=next(runtime.model.backbone.parameters()).device.type == "cpu", holdouts={})
        rng = np.random.default_rng(cfg["seed"])
        predictions = []
        for split, rows in cohorts.items():
            by_budget = {b: [] for b in budgets}
            summaries = {}
            # The validation sweep has already warmed this model and its tokenizer.
            for rep in range(cfg["timing_repeats"]):
                for b in rng.permutation(budgets).tolist():
                    mask = np.zeros(len(rows), dtype=bool)
                    torch.cuda.synchronize(runtime.device)
                    start = perf_counter()
                    probs, count = cascade(rows, fast, runtime, temp, cfg, b, routed_mask=mask)
                    torch.cuda.synchronize(runtime.device)
                    elapsed = perf_counter() - start
                    if count != int(mask.sum()):
                        raise ValueError("Recorded decisions differ from routed count")
                    by_budget[b].append(elapsed)
                    measures = dict(budget=b, llm_rows=count, **quality(rows, probs))
                    if rep and measures != summaries[b]:
                        raise ValueError("Decision counts changed between timing repetitions")
                    summaries[b] = measures
                    if not rep and b == selected:
                        predictions.extend(dict(split=split, id=r["id"], family=r["family"], target=r["target"],
                                                routed=bool(route), probabilities=p.tolist())
                                           for r, route, p in zip(rows, mask, probs, strict=True))
            result["holdouts"][split] = [dict(summaries[b], seconds=by_budget[b],
                                               median_seconds=median(by_budget[b]),
                                               rows_per_second=len(rows)/median(by_budget[b])) for b in budgets]
        write_jsonl(out / "predictions.jsonl", predictions)
        result["predictions_sha256"] = fingerprint(out / "predictions.jsonl")
        write_json(out / "budget.json", result)
