"""Sequential feedback replay. Fit on fresh, admitted SMS only. Lock all arms before testing."""
import argparse
import gc
import os
import random
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from ..decision.evaluation import answers, probabilities, read_jsonl, temperatures, write_jsonl
from ..io import read_json, write_json
from .data import Dataset, digest, manifest_for, output_directory, seal
from .labels import load_ledger
from .validation import development_score, quality

ARMS = ("badcase", "random", "uncertainty", "high_confidence")


def disjoint(*parts):
    ids, families = set(), set()
    for rows in parts:
        keys = {r["id"] for r in rows}
        groups = {r["family"] for r in rows}
        if len(keys) != len(rows) or keys & ids or groups & families:
            raise ValueError("Overlapping IDs or template families in feedback experiment")
        ids.update(keys)
        families.update(groups)


def shards(pool, rounds, seed, *, chronological=False):
    if chronological:
        families = [r["family"] for r in pool]
        if len(families) != len(set(families)):
            raise ValueError("Chronological incoming cohorts require one row per family")
    else:
        families = sorted({r["family"] for r in pool})
        random.Random(seed).shuffle(families)
    blocks = [[] for _ in range(rounds)]
    assignment = {family: i * rounds // len(families) for i, family in enumerate(families)}
    for row in pool:
        blocks[assignment[row["family"]]].append(row)
    return blocks


def sample(rows, probs, arm, limit, threshold, seed):
    ranked = []
    for row, (risk, action), p in zip(rows, answers(probs), probs, strict=True):
        risk_wrong, action_wrong = risk != row["target"][0], action != row["target"][1]
        confidence = p[risk] if risk_wrong else p[2 + action]
        error = bool(risk_wrong or action_wrong)
        ranked.append(dict(id=row["id"], family=row["family"], error=error, route_only=not risk_wrong,
                           high=error and confidence >= threshold, confidence=confidence,
                           source_changed=row.get("source_target", row["target"]) != row["target"],
                           uncertainty=abs(p[1] - .5)))
    errors = sum(r["error"] for r in ranked)
    high = sum(bool(r["high"]) for r in ranked)
    if arm in ("badcase", "high_confidence"):
        ranked = [r for r in ranked if r["high" if arm == "high_confidence" else "error"]]
        ranked.sort(key=lambda r: (r["route_only"], -r["confidence"], r["id"]))
    elif arm == "uncertainty":
        ranked.sort(key=lambda r: (r["uncertainty"], r["id"]))
    elif arm == "random":
        random.Random(seed).shuffle(ranked)
    else:
        raise ValueError("Unknown feedback arm")
    selected, seen = [], set()
    sampled_errors = source_changes = 0
    for row in ranked:
        if len(selected) == limit:
            break
        if row["family"] not in seen:
            seen.add(row["family"])
            selected.append(row["id"])
            sampled_errors += row["error"]
            source_changes += row["source_changed"]
    return dict(errors=errors, high_confidence_errors=high, selected=selected, sampled_errors=sampled_errors,
                sampled_source_disagreements=source_changes)


def transitions(rows, before, after):
    y = np.asarray([r["target"] for r in rows])
    a, b = answers(before) == y, answers(after) == y
    def counts(p, q):
        return dict(fixed=int((~p & q).sum()), regressed=int((p & ~q).sum()),
                    still_wrong=int((~p & ~q).sum()), still_correct=int((p & q).sum()))
    return dict(joint=counts(a.all(1), b.all(1)), risk=counts(a[:, 0], b[:, 0]))


def encode_decisions(probs):
    """One digit per row in the dataset's fixed split order, independent of targets."""
    return "".join(str(3 * risk + route) for risk, route in answers(probs))


def decode_decisions(trace, size):
    """Reconstruct hard answers for quality and transitions, never for calibration."""
    if not isinstance(trace, str) or len(trace) != size or set(trace) - set("012345"):
        raise ValueError("Invalid feedback decisions")
    risk, route = np.divmod(np.fromiter(trace, dtype=int), 3)
    return np.column_stack((np.eye(2)[risk], np.eye(3)[route]))


def rank(report):
    error, joint = development_score(report)
    return error, -joint


def publish(path, study):
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        pending = Path(temp.name)
    try:
        write_json(pending, dict(study, study_id=digest(study)))
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def seal_shared(work, dest, source, links, meta):
    """Hash shared components at staging time, then bind links relative to their published location."""
    for name in links:
        item = (source / name).resolve(strict=True)
        (work / name).symlink_to(item, target_is_directory=item.is_dir())
    seal(work, meta)
    for name in links:
        item = (source / name).resolve(strict=True)
        (work / name).unlink()
        relative = os.path.relpath(item, (dest / name).parent)
        (work / name).symlink_to(relative, target_is_directory=item.is_dir())


class Replay:
    """The head arm caches only five hidden vectors per row. A LoRA fit uses the original recipe."""
    def __init__(self, args, cfg):
        from .train import training_labels

        data = Dataset(args.data)
        meta = manifest_for(args.model)
        ledger, labels_id = load_ledger(args.governance, data)
        if data.id != meta["dataset_id"] or labels_id != meta["labels_id"]:
            raise ValueError("Expected a matching checkpoint, data and governance")
        if meta["parent_artifact"] is not None and args.incoming is None:
            raise ValueError("Archived feedback requires a first-round model")
        recipe = meta["recipe"]
        train = data.rows("train")
        groups = {"sms_train": training_labels(train, ledger, recipe)}
        self.development = {"validation": data.rows("validation")}
        self.holdout_names = ["test"]
        if recipe["adapt_comments"]:
            groups["video_support"] = data.rows("video_support")
            self.development["video_calibration"] = data.rows("video_calibration")
            self.holdout_names.append("video_holdout")
        expected = [dict(id=r["id"], target=r["target"], source=s) for s, rows in groups.items() for r in rows]
        training = read_jsonl(args.model / "training-ids.jsonl")
        updates = ("sms_feedback", "fast_feedback")
        previous = {r["id"] for r in training if r["source"] in updates}
        if (expected != [r for r in training if r["source"] not in updates]
                or len(training) != len({r["id"] for r in training})
                or any(sum(r["source"] == s for r in training) != meta["sizes"].get(s, 0) for s in updates)
                or bool(previous) != (meta["parent_artifact"] is not None)):
            raise ValueError("Training IDs or targets do not match the admitted training splits")
        feedback = data.rows("feedback")
        self.reserved = [train, groups.get("video_support", []), feedback, *self.development.values()]
        disjoint(*self.reserved)
        if args.incoming is None:
            original = {r["id"]: r["target"] for r in feedback}
            pool = [dict(r, source_target=original[r["id"]]) for r in training_labels(feedback, ledger, recipe)]
        else:
            from .events import incoming_rows
            pool = incoming_rows(args.incoming, data, meta)
            if previous.intersection(r["id"] for r in pool):
                raise ValueError("Incoming feedback overlaps a previous training interval")
            disjoint(*self.reserved, pool)
            self.reserved.append(pool)
        self.blocks = shards(pool, args.rounds, recipe["seed"], chronological=args.incoming is not None)
        self.args, self.data, self.meta = args, data, meta
        self.initial = os.path.relpath(args.model, args.out)
        self.settings = dict(dataset_id=data.id, labels_id=labels_id, artifact_id=meta["artifact_id"],
                             initial=self.initial, seed=recipe["seed"], rounds=args.rounds, admitted=len(pool),
                             incoming_sha256=digest(pool) if args.incoming is not None else None,
                             update=args.update, head_steps=args.head_steps if args.update == "head" else None,
                             high_confidence=cfg["high_confidence"], limit=cfg["feedback_limit"],
                             batch_size=args.batch_size, precision="bf16",
                             criterion="mean_sms_fpr_comment_fnr" if recipe["adapt_comments"] else "sms_joint_error")
        self.features, self.predictions = {}, {}
        self.runtime = self.loaded = None

    def scores(self, name, split, rows):
        from .model import Runtime
        source = self.initial if self.args.update == "head" else name
        if self.loaded != source:
            self.runtime = None
            gc.collect()
            self.runtime = Runtime(self.args.out / source)
            self.loaded = source
        if self.args.update == "lora":
            return self.runtime.scores(rows, self.args.batch_size)
        # Capture exactly the features passed into DecisionModel.head, in semantic order.
        import torch
        from safetensors.torch import load_file
        if split not in self.features:
            batch = []
            hook = self.runtime.model.head.register_forward_pre_hook(
                lambda module, inputs: batch.append(inputs[0].detach().cpu()))
            try:
                reference = self.runtime.scores(rows, self.args.batch_size)
            finally:
                hook.remove()
            x = torch.cat(batch)
            check = (x @ self.runtime.model.head.weight.detach().cpu().T).squeeze(-1).numpy()
            np.testing.assert_allclose(check, reference, rtol=1e-4, atol=1e-4)
            self.features[split] = x
        weight = load_file(str(self.args.out / name / "head.safetensors"))["weight"]
        return (self.features[split] @ weight.T).squeeze(-1).double().numpy()

    def predict(self, name, split, rows):
        if not rows:
            return np.empty((0, 5))
        key = (name, split)
        if key not in self.predictions:
            domain = "comments" if split.startswith("video_") else "sms"
            temp = read_json(self.args.out / name / "model.json")["temperatures"][domain]
            self.predictions[key] = probabilities(self.scores(name, split, rows), temp)
        return self.predictions[key]

    def evaluate(self, name, splits, baseline=None):
        reports, changes, decisions = {}, {}, {}
        for split, rows in splits.items():
            pred = self.predict(name, split, rows)
            decisions[split] = encode_decisions(pred)
            reports[split] = quality(rows, pred)
            if baseline is not None:
                changes[split] = transitions(rows, self.predict(baseline, split, rows), pred)
        return dict(metrics=reports, changes=changes, decisions=decisions)

    def fit_head(self, parent, dest, split, rows, selected):
        import torch
        from safetensors.torch import load_file, save_file
        from .train import decision_loss

        prev = self.args.out / parent
        meta = read_json(prev / "model.json")
        recipe = meta["recipe"]
        indices = {r["id"]: i for i, r in enumerate(rows)}
        take = [indices[key] for key in selected]
        batch = [rows[i] for i in take]
        x = self.features[split][take]
        weight = load_file(str(prev / "head.safetensors"))["weight"].requires_grad_()
        optimizer = torch.optim.AdamW([weight], lr=recipe["learning_rate"])
        for _ in range(self.args.head_steps):
            optimizer.zero_grad(set_to_none=True)
            logits = (x @ weight.T).squeeze(-1)
            loss = decision_loss(logits, batch, recipe["distill_weight"]) / len(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([weight], 1., error_if_nonfinite=True)
            optimizer.step()
        calibrated = {}
        for part, items in self.development.items():
            self.predict(parent, part, items)
            z = (self.features[part] @ weight.detach().T).squeeze(-1).double().numpy()
            calibrated["sms" if part == "validation" else "comments"] = temperatures(z, [r["target"] for r in items])
        calibrated.setdefault("comments", calibrated["sms"])
        sizes = meta["sizes"].copy()
        sizes["sms_feedback"] = sizes.get("sms_feedback", 0) + len(batch)
        with output_directory(dest) as work:
            save_file({"weight": weight.detach()}, str(work / "head.safetensors"))
            training = read_jsonl(prev / "training-ids.jsonl")
            training.extend(dict(id=r["id"], target=r["target"], source="sms_feedback") for r in batch)
            write_jsonl(work / "training-ids.jsonl", training)
            info = dict(dataset_id=self.data.id, base=meta["base"], labels_id=meta["labels_id"],
                        parent_artifact=meta["artifact_id"], max_tokens=meta["max_tokens"], recipe=recipe,
                        sizes=sizes, temperatures=calibrated, trainable_parameters=weight.numel(),
                        parameters=meta["parameters"], update="frozen_backbone_head", steps=self.args.head_steps,
                        fast_artifact=self.meta.get("fast_artifact", self.meta["artifact_id"]))
            seal_shared(work, dest, self.args.model, ("tokenizer", "adapter", "fast"), info)

    def fit_lora(self, dest, parent_id, cumulative):
        from .train import train
        self.runtime = self.loaded = None
        gc.collect()
        recipe = self.meta["recipe"]
        info = dict(dataset_id=self.data.id, labels_id=self.meta["labels_id"], recipe=recipe,
                    base=self.meta["base"], parent_artifact=parent_id, selected=cumulative)
        with TemporaryDirectory(dir=self.args.out) as temp:
            write_json(Path(temp) / "selection.json", dict(info, selection_id=digest(info)))
            args = SimpleNamespace(data=self.args.data, governance=self.args.governance, feedback=Path(temp),
                                   adapt_comments=recipe["adapt_comments"], out=dest)
            train(args, dict(recipe, eval_batch_size=self.args.batch_size))

    def fit(self, parent, split, rows, selected):
        source = self.args.out / parent
        parent_id = read_json(source / "model.json")["artifact_id"]
        previous = [r["id"] for r in read_jsonl(source / "training-ids.jsonl") if r["source"] == "sms_feedback"]
        cumulative = previous + selected
        if (len(set(cumulative)) != len(cumulative) or not set(selected) <= {r["id"] for r in rows}):
            raise ValueError("Expected only fresh admitted IDs from the current shard")
        name = "candidate-" + digest([self.settings, parent_id, selected])[:16]
        dest = self.args.out / name
        if not dest.exists():
            if self.args.update == "head":
                self.fit_head(parent, dest, split, rows, selected)
            else:
                self.fit_lora(dest, parent_id, cumulative)
        saved = manifest_for(dest)
        actual = [r["id"] for r in read_jsonl(dest / "training-ids.jsonl") if r["source"] == "sms_feedback"]
        if (saved["parent_artifact"] != parent_id or saved["dataset_id"] != self.data.id
                or saved["labels_id"] != self.meta["labels_id"] or saved["recipe"] != self.meta["recipe"]
                or actual != cumulative):
            raise ValueError("Mismatched feedback checkpoint")
        return name, saved["artifact_id"]


def restore_decisions(engine, study):
    """Upgrade an older study only if every replay agrees with its original aggregates."""
    parents = {arm["candidate"]: arm["parent"] for step in study["rounds"]
               for arm in step["arms"].values() if arm["candidate"] is not None}
    parents[engine.initial] = None
    changed = False
    for section in ("models", "holdouts"):
        missing = [name for name, rec in study.get(section, {}).items() if "decisions" not in rec]
        if not missing:
            continue
        if section == "holdouts":
            if "selected" not in study:
                raise ValueError("Feedback winner must be locked before replaying holdouts")
            splits = {s: engine.data.rows(s) for s in engine.holdout_names}
            disjoint(*engine.reserved, *splits.values())
        else:
            splits = engine.development
        for name in missing:
            record = study[section][name]
            baseline = parents[name] if section == "models" else (None if name == engine.initial else engine.initial)
            replay = engine.evaluate(name, splits, baseline)
            if any(replay[k] != record[k] for k in ("metrics", "changes")):
                raise ValueError(f"Cannot restore different feedback decisions for {name}")
            record["decisions"] = replay["decisions"]
            changed = True
    return changed


def run(engine, out, holdouts):
    settings, initial = engine.settings, engine.initial
    path = out / "study.json"
    if path.exists():
        study = read_json(path)
        if study.pop("study_id") != digest(study) or study["settings"] != settings:
            raise ValueError("Existing feedback study is corrupt or uses different settings")
        for key, item in study["models"].items():
            if manifest_for(out / key)["artifact_id"] != item["artifact_id"]:
                raise ValueError("Changed feedback checkpoint")
        if restore_decisions(engine, study):
            publish(path, study)
    else:
        if out.exists() and any(out.iterdir()):
            raise ValueError("Use an empty output directory or resume a matching study")
        out.mkdir(parents=True, exist_ok=True)
        study = dict(settings=settings, rounds=[], incumbents=dict.fromkeys(ARMS, initial), models={})
        publish(path, study)
    models = study["models"]
    if initial not in models and (settings["admitted"] or holdouts):
        models[initial] = dict(artifact_id=settings["artifact_id"], **engine.evaluate(initial, engine.development))
        publish(path, study)
    for i, rows in enumerate(engine.blocks, start=1):
        if i <= len(study["rounds"]):
            continue
        split = f"feedback-{i}"
        step = dict(round=i, admitted=len(rows), ids_sha256=digest([r["id"] for r in rows]), arms={})
        limit = settings["limit"]
        for arm in ARMS:
            parent = study["incumbents"][arm]
            probs = engine.predict(parent, split, rows)
            entry = sample(rows, probs, arm, limit, settings["high_confidence"], settings["seed"] + i)
            step["arms"][arm] = dict(entry, parent=parent, accepted=False, candidate=None)
            chosen = entry["selected"]
            if arm == "badcase":
                limit = len(chosen)  # Match the reference arm's acquisition count for both unfiltered controls.
            if not chosen:
                continue
            child, artifact = engine.fit(parent, split, rows, chosen)
            if child not in models:
                models[child] = dict(artifact_id=artifact, **engine.evaluate(child, engine.development, parent))
            better = rank(models[child]["metrics"]) < rank(models[parent]["metrics"])
            step["arms"][arm].update(candidate=child, accepted=better)
            if better:
                study["incumbents"][arm] = child
        study["rounds"].append(step)
        publish(path, study)
        print(f"Feedback round {i} complete, admitted {len(rows)}", flush=True)
    # Use a fixed tie order even after a JSON resume has sorted the dictionary keys.
    choices = [initial, *(study["incumbents"][arm] for arm in ARMS)]
    if "selected" not in study:
        # Prefer the untouched model on an exact tie. Test outcomes never enter ranking.
        study["selected"] = min(choices, key=lambda k: rank(models[k]["metrics"])) if models else initial
        publish(path, study)
    if holdouts and "holdouts" not in study:
        tests = {s: engine.data.rows(s) for s in engine.holdout_names}
        disjoint(*engine.reserved, *tests.values())
        # With a shared backbone every locked head can be compared at no additional forward-pass cost.
        targets = models if settings["update"] == "head" else dict.fromkeys(choices)
        study["holdouts"] = {name: engine.evaluate(name, tests, None if name == initial else initial)
                             for name in targets}
        publish(path, study)
    return study


def main(argv=None):
    from .__main__ import config
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[2] / "llm.json")
    for name in ("data", "model", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    labels = cli.add_mutually_exclusive_group(required=True)
    labels.add_argument("--governance", type=Path)
    labels.add_argument("--public-labels", action="store_true")
    cli.add_argument("--incoming", type=Path, help="use a new auto-governed cohort in place of archived feedback")
    cli.add_argument("--rounds", type=int, default=3)
    cli.add_argument("--batch-size", type=int)
    cli.add_argument("--update", choices=("head", "lora"), default="head")
    cli.add_argument("--head-steps", type=int, default=8)
    cli.add_argument("--holdouts", action="store_true", help="evaluate locked heads or LoRA arm winners on held-out splits")
    args = cli.parse_args(argv)
    if args.incoming is not None and args.update != "head":
        cli.error("Incoming cohorts currently support --update head only")
    cfg = config(args.config)
    if args.batch_size is None:
        args.batch_size = cfg["eval_batch_size"]
    if min(args.batch_size, args.rounds, args.head_steps) < 1:
        cli.error("Positive batch size, rounds and head steps required")
    study = run(Replay(args, cfg), args.out, args.holdouts)
    print(f"Selected {args.out / study['selected']}")


if __name__ == "__main__":
    main()
