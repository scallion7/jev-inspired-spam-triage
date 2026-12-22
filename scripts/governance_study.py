"""Run the fixed-split label ablations, validation selection and matched-seed replication."""
from itertools import combinations

from risk_funnel.decision.evaluation import read_jsonl
from risk_funnel.io import read_json, write_json
from risk_funnel.llm.data import Dataset, digest, labelled, manifest_for, output_directory
from risk_funnel.llm.labels import load_ledger
from risk_funnel.llm.validation import development_score

PUBLIC = "public-9b-adapted"
SOFT = "governed-9b-adapted"
ORIGINAL = SOFT + "-original-hard"
GOVERNED = SOFT + "-consensus-hard"
CANDIDATES = (ORIGINAL, GOVERNED, SOFT)
SEEDS = (42, 43, 44)


def model_name(arm, seed):
    return arm if seed == SEEDS[0] else f"{arm}-seed{seed}"


def check_inputs(run):
    data = Dataset(run / "data")
    parts = {s: data.rows(s) for s in ("train", "feedback", "validation", "test", "video_support",
                                       "video_calibration", "video_holdout")}
    for key in ("id", "family"):
        groups = {s: {v[key] for v in rows} for s, rows in parts.items()}
        if any(groups[a] & groups[b] for a, b in combinations(groups, 2)):
            raise ValueError(f"Partitions overlap by {key}")
    ledger, label_id = load_ledger(run / "labels-strict", data)
    original = labelled(parts["train"], ledger, label_source="original", soft_supervision=False)
    hard = labelled(parts["train"], ledger, soft_supervision=False)
    soft = labelled(parts["train"], ledger)
    if ([r["id"] for r in original] != [r["id"] for r in hard] or
            [r["id"] for r in hard] != [r["id"] for r in soft] or
            any(v["target"] != w["target"] for v, w in zip(hard, soft, strict=True)) or
            any(v["teacher_spam"] is not None for v in original + hard) or
            any(v["teacher_spam"] is None for v in soft)):
        raise ValueError("Ablation switches changed unintended training inputs")
    changed = sum(a["target"][0] != b["target"][0] for a, b in zip(original, hard, strict=True))
    cfg = read_json(run.parents[1] / "llm.json")
    if (data.meta["seed"], cfg["seed"], len(soft), len(parts["video_support"]), changed) != (42, 42, 1110, 256, 31):
        raise ValueError("Dataset or treatment differs from the fixed experiment")
    for arm, rows, source in [(PUBLIC, parts["train"], "public"), (SOFT, soft, label_id)]:
        meta = read_json(run / arm / "model.json")
        saved = read_jsonl(run / arm / "training-ids.jsonl")
        expected = [dict(id=v["id"], source=s, target=v["target"])
                    for s, items in (("sms_train", rows), ("video_support", parts["video_support"])) for v in items]
        if (meta["dataset_id"] != data.id or meta["labels_id"] != source or meta["base"] != cfg["student"]
                or saved != expected):
            raise ValueError(f"Archived seed-42 baseline differs from the study protocol: {arm}")
    print(f"Verified frozen partitions, controls, {len(hard)} admitted SMS, {changed} label changes", flush=True)


def run_study(stage, run):
    check_inputs(run)

    def require(name, marker, command, *args):
        if not stage(name, marker, command, *args):
            raise RuntimeError(f"Study stage failed: {name}")

    def fit(arm, seed):
        model = model_name(arm, seed)
        flags = ["--public-labels"] if arm == PUBLIC else ["--governance", run / "labels-strict"]
        if arm in (ORIGINAL, GOVERNED):
            flags += ["--label-source", "original" if arm == ORIGINAL else "governed", "--no-soft-supervision"]
        require(model, "model.json", "train", "--training-seed", seed, "--adapt-comments", *flags)
        return model

    def score(model):
        for split in ("test", "video_holdout"):
            require(f"{model}-{split}", "report.json", "evaluate", "--model", run / model, "--split", split)

    for arm in (ORIGINAL, GOVERNED):
        fit(arm, 42)
    for arm in (*CANDIDATES, PUBLIC):
        require(arm + "-validation", "validation.json", "validate", "--model", run / arm)
    chosen = select_candidate(run)
    for arm in (ORIGINAL, GOVERNED):
        score(arm)
    for left, right in ((PUBLIC, ORIGINAL), (ORIGINAL, GOVERNED), (GOVERNED, SOFT)):
        for split in ("test", "video_holdout"):
            require(f"{left}-vs-{right}-{split}", "comparison.json", "compare", "--split", split,
                    "--left", run / f"{left}-{split}", "--right", run / f"{right}-{split}")
    for seed in SEEDS[1:]:
        for arm in (chosen, PUBLIC):
            score(fit(arm, seed))
    require(chosen + "-budget", "budget.json", "budget-study", "--model", run / chosen)
    return 0


def select_candidate(run):
    results = {}
    for arm in (*CANDIDATES, PUBLIC):
        v = read_json(run / (arm + "-validation") / "validation.json")
        if v["artifact_id"] != read_json(run / arm / "model.json")["artifact_id"]:
            raise ValueError(f"Validation model mismatch for {arm}")
        cost, joint = development_score(v)
        results[arm] = dict(artifact_id=v["artifact_id"], mean_error_rate=cost, mean_joint_accuracy=joint)
    chosen = min(CANDIDATES, key=lambda arm: (results[arm]["mean_error_rate"], -results[arm]["mean_joint_accuracy"],
                                              CANDIDATES.index(arm)))
    decision = dict(selected=chosen, control=PUBLIC, seeds=list(SEEDS), validation=results)
    out = run / "ablation-selection"
    if out.exists():
        if read_json(out / "selection.json") != decision:
            raise ValueError("Previously pinned candidate differs from the validation-only selection")
    else:
        with output_directory(out) as temp:
            write_json(temp / "selection.json", decision)
    return chosen


def transitions(run, left, right, split):
    import numpy as np
    from collections import Counter
    from risk_funnel.corpus import slice_names
    from risk_funnel.decision.evaluation import answers
    from risk_funnel.llm.evaluate import canonical
    dataset = Dataset(run / "data")
    _, rows, p = canonical(run / f"{left}-{split}", dataset, split)
    _, _, q = canonical(run / f"{right}-{split}", dataset, split)
    y = np.array([r["target"][0] for r in rows])
    a, b = answers(p)[:, 0], answers(q)[:, 0]
    result = {}
    for flag, mask in (("new_fp", (y == 0) & (a == 0) & (b == 1)),
                       ("resolved_fp", (y == 0) & (a == 1) & (b == 0)),
                       ("new_fn", (y == 1) & (a == 1) & (b == 0)),
                       ("resolved_fn", (y == 1) & (a == 0) & (b == 1))):
        slices = Counter(key for i in np.flatnonzero(mask) for key in slice_names(rows[i]["text"]))
        result[flag] = dict(rows=int(mask.sum()), overlapping_slices=dict(slices))
    return result


def verify_study(run):
    import numpy as np
    from risk_funnel.decision.revision_data import fingerprint
    from risk_funnel.llm.evaluate import canonical
    from risk_funnel.llm.validation import choose_budget, quality

    check_inputs(run)
    data = Dataset(run / "data")
    cfg = read_json(run.parents[1] / "llm.json")
    ledger, gid = load_ledger(run / "labels-strict", data)
    chosen = select_candidate(run)
    cohorts = {42: (PUBLIC, ORIGINAL, GOVERNED, SOFT), 43: (PUBLIC, chosen), 44: (PUBLIC, chosen)}
    results = {}
    for seed, arms in cohorts.items():
        for arm in arms:
            name = model_name(arm, seed)
            meta = manifest_for(run / name)
            if (meta["dataset_id"] != data.id or meta["labels_id"] != ("public" if arm == PUBLIC else gid)
                    or meta["parent_artifact"] is not None or meta["base"] != cfg["student"]):
                raise ValueError(f"Invalid model provenance for {name}")
            recipe = meta["recipe"]
            expected = dict(read_json(run / PUBLIC / "model.json")["recipe"], seed=seed)
            if arm in (ORIGINAL, GOVERNED):
                expected["distill_weight"] = 0.
            if arm == ORIGINAL:
                expected["label_source"] = "original"
            if recipe != expected:
                raise ValueError(f"Training recipe mismatch for {name}")
            train = data.rows("train")
            if arm != PUBLIC:
                train = labelled(train, ledger, label_source=recipe.get("label_source", "governed"),
                                 soft_supervision=recipe["distill_weight"] > 0)
            groups = [("sms_train", train), ("video_support", data.rows("video_support"))]
            ids = [dict(id=r["id"], target=r["target"], source=s) for s, records in groups for r in records]
            if ids != read_jsonl(run / name / "training-ids.jsonl"):
                raise ValueError(f"Training IDs or targets differ for {name}")
            results[name] = {}
            for s in ("test", "video_holdout"):
                rep, rows, probs = canonical(run / f"{name}-{s}", data, s)
                actual = quality(rows, probs)
                if (rep["artifact_id"] != meta["artifact_id"] or actual["fp"] != rep["risk_confusion"]["fp"]
                        or actual["fn"] != rep["risk_confusion"]["fn"]
                        or actual["joint_accuracy"] != rep["decision"]["joint_accuracy"]):
                    raise ValueError(f"Invalid evaluation metrics for {name} {s}")
                results[name][s] = dict(fp=actual["fp"], fn=actual["fn"], joint_accuracy=actual["joint_accuracy"])
    for left, right in ((PUBLIC, ORIGINAL), (ORIGINAL, GOVERNED), (GOVERNED, SOFT)):
        for s in ("test", "video_holdout"):
            diff = read_json(run / f"{left}-vs-{right}-{s}/comparison.json")
            if (diff["left"] != read_json(run / left / "model.json")["artifact_id"]
                    or diff["right"] != read_json(run / right / "model.json")["artifact_id"]
                    or not np.isclose(diff["joint_accuracy_delta"], results[right][s]["joint_accuracy"]
                                      - results[left][s]["joint_accuracy"])):
                raise ValueError(f"Paired comparison mismatch for {left} vs {right} on {s}")
    budget_dir = run / (chosen + "-budget")
    report = read_json(budget_dir / "budget.json")
    prediction_file = budget_dir / "predictions.jsonl"
    if (report["artifact_id"] != read_json(run / chosen / "model.json")["artifact_id"]
            or report["selected_budget"] != choose_budget(report["validation_grid"])
            or fingerprint(prediction_file) != report["predictions_sha256"]):
        raise ValueError("Budget selection, checkpoint or prediction checksum mismatch")
    predictions = read_jsonl(prediction_file)
    from risk_funnel.llm.validation import external_sms
    fresh, source = external_sms(run.parents[1] / ".cache", data)
    if source != report["external_source"]:
        raise ValueError("Independent SMS corpus provenance mismatch")
    for s, rows in (("test", data.rows("test")), ("exais_received", fresh)):
        selected = next(v for v in report["holdouts"][s] if v["budget"] == report["selected_budget"])
        recs = [r for r in predictions if r["split"] == s]
        if [(r["id"], r["target"]) for r in recs] != [(r["id"], r["target"]) for r in rows]:
            raise ValueError(f"Budget predictions do not match {s} IDs and targets")
        actual = quality(rows, np.asarray([r["probabilities"] for r in recs]))
        if (sum(r["routed"] for r in recs) != selected["llm_rows"] or
                any(selected[k] != v for k, v in actual.items())):
            raise ValueError(f"Budget metrics do not match predictions for {s}")
    return results


def extended_models(run):
    import re

    history = read_json(run / "feedback-loop/study.json")
    initial = history["settings"]["initial"]
    base = manifest_for(run / SOFT)
    if (history.pop("study_id") != digest(history) or initial != "../" + SOFT
            or history["settings"]["update"] != "head"
            or history["models"][initial]["artifact_id"] != base["artifact_id"]):
        raise ValueError("Expected a complete shared-backbone feedback study")
    names = [f"governed-{size}-adapted" for size in ("2b", "4b")]
    for name, entry in sorted(history["models"].items()):
        if name == initial:
            continue
        if not re.fullmatch(r"candidate-[0-9a-f]{16}", name):
            raise ValueError("Invalid feedback path")
        folder = run / "feedback-loop" / name
        if manifest_for(folder)["artifact_id"] != entry["artifact_id"]:
            raise ValueError("Wrong feedback checkpoint")
        for component in ("adapter", "fast", "tokenizer"):
            if (folder / component).resolve(strict=True) != (run / SOFT / component).resolve(strict=True):
                raise ValueError("Unexpected shared component")
        names.append("feedback-loop/" + name)
    return names


def package_models(run, destination, *, extended=False):
    """Package the additional checkpoints declared by tracked model manifests."""
    import gzip
    import os
    import tarfile
    from pathlib import Path
    from tempfile import NamedTemporaryFile

    if extended:
        names = extended_models(run)
    else:
        selected = read_json(run / "ablation-selection/selection.json")["selected"]
        names = [SOFT, SOFT + "-retrained", ORIGINAL, GOVERNED]
        names.extend(model_name(arm, seed) for seed in SEEDS[1:] for arm in (PUBLIC, selected))
    stored = {}
    with NamedTemporaryFile(dir=destination.parent, delete=False) as staging:
        temp = Path(staging.name)
    try:
        with temp.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w|") as archive:
                for name in names:
                    folder = run / name
                    files = manifest_for(folder)["files"]
                    if name.startswith("feedback-loop/"):
                        # Reuse the existing governance release. Never archive an arbitrary link target.
                        for component in ("adapter", "fast", "tokenizer"):
                            member = tarfile.TarInfo(f"runs/gpu2/{name}/{component}")
                            member.type = tarfile.SYMTYPE
                            member.linkname = f"../../{SOFT}/{component}"
                            archive.addfile(member)
                        files = {k: files[k] for k in ("head.safetensors", "training-ids.jsonl")}
                    for path, sha in sorted(files.items()):
                        member = tarfile.TarInfo(f"runs/gpu2/{name}/{path}")
                        member.mode = 0o644
                        if sha in stored:
                            member.type, member.linkname = tarfile.LNKTYPE, stored[sha]
                            archive.addfile(member)
                        else:
                            file = folder / path
                            member.size = file.stat().st_size
                            with file.open("rb") as contents:
                                archive.addfile(member, contents)
                            stored[sha] = member.name
        os.link(temp, destination)
    finally:
        temp.unlink(missing_ok=True)


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path(__file__).resolve().parents[1] / "runs/gpu2")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="verify all completed ablations and replications")
    mode.add_argument("--archive", type=Path, help="package manifest-verified checkpoint files into a new tar.gz")
    mode.add_argument("--archive-extended", type=Path, help="package matched students and shared feedback heads")
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify_study(args.run), indent=2))
    elif args.archive:
        package_models(args.run, args.archive)
    elif args.archive_extended:
        package_models(args.run, args.archive_extended, extended=True)
    else:
        check_inputs(args.run)
        print(json.dumps({s: transitions(args.run, PUBLIC, SOFT, s) for s in ("test", "video_holdout")}, indent=2))
