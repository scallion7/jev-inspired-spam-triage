import os
import random
from collections import Counter
from importlib.metadata import version

import numpy as np
import torch
import torch.nn.functional as F
from peft import set_peft_model_state_dict
from safetensors.torch import load_file

from ..decision.evaluation import answers, probabilities, summarize, temperatures, write_jsonl
from ..fast import FastModel
from ..io import read_json, write_json
from .data import Dataset, as_messages, digest, labelled, output_directory
from .labels import load_ledger
from .model import Runtime, cuda_device, manifest_for, new_student, save_weights, scores, seal
from .prompt import ALL_ORDERS


def recipe(cfg, adapted):
    keys = ("student", "seed", "max_tokens", "rank", "alpha", "lora_dropout", "lora_modules",
            "epochs", "batch_size", "gradient_accumulation", "learning_rate", "distill_weight")
    result = dict({k: cfg[k] for k in keys}, adapt_comments=adapted)
    if cfg.get("label_source") == "original":
        result["label_source"] = "original"
    return result


def training_labels(rows, ledger, training_recipe):
    return labelled(rows, ledger, label_source=training_recipe.get("label_source", "governed"),
                    soft_supervision=training_recipe["distill_weight"] > 0)


def loss_sum(model, codec, batch, orders, device, weight):
    logits = model(*codec.batch(batch, orders, device))
    return decision_loss(logits, batch, weight)


def decision_loss(logits, batch, weight):
    device = logits.device
    y = torch.tensor([r["target"] for r in batch], device=device)
    risk = F.cross_entropy(logits[:, :2], y[:, 0], reduction="none")
    action = F.cross_entropy(logits[:, 2:], y[:, 1], reduction="none")
    soft = torch.tensor([r["teacher_spam"] if r.get("teacher_spam") is not None else -1.
                         for r in batch], dtype=torch.float32, device=device)
    p = soft.clamp_min(0)
    nll = -(torch.stack((1-p, p), 1) * F.log_softmax(logits[:, :2], dim=1)).sum(1)
    risk = torch.where(soft >= 0, (1-weight)*risk + weight*nll, risk)
    return (risk + action).sum() / 2


def gradient_probe(data, cfg, device):
    """Check real adapter and head gradients on the same two training messages."""
    train_rows = data.rows("train")
    cases = [next(r for r in train_rows if r["target"][0] == label) for label in (0, 1)]
    torch.manual_seed(cfg["seed"])
    model, codec, spec = new_student(cfg, device)
    model.train()
    for i, row in enumerate(cases):
        (loss_sum(model, codec, [row], [ALL_ORDERS[i]], device, 0.) / len(cases)).backward()
    norms = [p.grad.float().norm() for n, p in model.named_parameters() if "lora_" in n and p.grad is not None]
    if not norms or model.head.weight.grad is None:
        raise RuntimeError("Missing gradients on the adapter or decision head")
    adapter_norm = torch.stack(norms).norm().item()
    head_norm = model.head.weight.grad.norm().item()
    if not all(np.isfinite(v) and v > 0 for v in (adapter_norm, head_norm)):
        raise RuntimeError("Expected finite nonzero adapter and head gradients")
    return dict(base=spec, device=torch.cuda.get_device_name(device), torch=str(torch.__version__),
                cuda=torch.version.cuda, dataset_id=data.id, training_ids=[r["id"] for r in cases],
                adapter_grad_norm=adapter_norm, head_grad_norm=head_norm)


def preflight(args, cfg):
    with output_directory(args.out) as out:
        write_json(out / "preflight.json", gradient_probe(Dataset(args.data), cfg, cuda_device()))


def train_epoch(model, codec, rows, optimizer, cfg, device, epoch):
    model.train()
    rng = random.Random(cfg["seed"] + epoch)
    shuffled = rows.copy()
    rng.shuffle(shuffled)
    batch_size = cfg["batch_size"]
    group_size = batch_size * cfg["gradient_accumulation"]
    loss_total = torch.zeros((), device=device)
    for start in range(0, len(rows), group_size):
        group = shuffled[start:start + group_size]
        optimizer.zero_grad(set_to_none=True)
        for offset in range(0, len(group), batch_size):
            batch = group[offset:offset + batch_size]
            loss = loss_sum(model, codec, batch, [rng.choice(ALL_ORDERS) for _ in batch],
                            device, cfg["distill_weight"])
            (loss / len(group)).backward()
            loss_total += loss.detach()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0,
                                      error_if_nonfinite=True)
        optimizer.step()
    return loss_total.item() / len(rows)


def load_feedback(path, data, label_id, training_recipe, pool):
    info = read_json(path / "selection.json")
    key = info.pop("selection_id")
    if (key != digest(info) or info["dataset_id"] != data.id or info["labels_id"] != label_id or
            info["recipe"] != training_recipe):
        raise ValueError("Feedback requires the parent dataset, label version and training recipe")
    by_id = {r["id"]: r for r in pool}
    ids = info["selected"]
    if not ids or len(ids) != len(set(ids)) or set(ids) - by_id.keys():
        raise ValueError("Feedback IDs must be unique admitted members of the feedback split, with at least one row")
    return [by_id[i] for i in ids], info["base"], info["parent_artifact"]


def train(args, cfg):
    data = Dataset(args.data)
    ledger, label_id = load_ledger(args.governance, data)
    training_recipe = recipe(cfg, args.adapt_comments)
    train_rows = training_labels(data.rows("train"), ledger, training_recipe)
    val = data.rows("validation")
    groups = {"sms_train": train_rows}
    parent = None
    if args.feedback:
        extra, pinned_base, parent = load_feedback(args.feedback, data, label_id, training_recipe,
                                                   training_labels(data.rows("feedback"), ledger, training_recipe))
        cfg = {**cfg, "student": pinned_base}
        groups["sms_feedback"] = extra
    if args.adapt_comments:
        groups["video_support"] = data.rows("video_support")
    rows = [r for members in groups.values() for r in members]
    if len({r["target"][0] for r in rows}) != 2:
        raise ValueError("Training requires admitted examples from both risk classes")
    device = cuda_device()
    with output_directory(args.out) as out:
        torch.manual_seed(cfg["seed"])
        model, codec, spec = new_student(cfg, device)
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=cfg["learning_rate"])
        num_trainable = sum(p.numel() for p in trainable)
        num_total = sum(p.numel() for p in model.parameters())
        history, best = [], -1.
        for epoch in range(1, cfg["epochs"] + 1):
            loss = train_epoch(model, codec, rows, optimizer, cfg, device, epoch)
            model.eval()
            z = scores(model, codec, val, device, cfg["eval_batch_size"])
            metric = summarize([r["target"] for r in val], [probabilities(z, (1., 1.))])["joint_accuracy"]
            history.append(dict(epoch=epoch, training_loss=loss, sms_validation_joint=metric))
            print(f"epoch {epoch}  loss {loss:.4f}  validation joint accuracy {metric:.4f}", flush=True)
            if metric > best:
                best, best_epoch = metric, epoch
                save_weights(model, out)
        del optimizer, trainable
        model.zero_grad(set_to_none=True)
        # Calibrate the selected checkpoint with the same merged BF16 weights used for serving.
        set_peft_model_state_dict(model.backbone, load_file(str(out / "adapter" / "adapter_model.safetensors")))
        model.head.load_state_dict(load_file(str(out / "head.safetensors")))
        model.backbone = model.backbone.merge_and_unload()
        model.eval()
        def calibrate(items):
            return temperatures(scores(model, codec, items, device, cfg["eval_batch_size"]), [r["target"] for r in items])
        temps = {"sms": calibrate(val)}
        temps["comments"] = calibrate(data.rows("video_calibration")) if args.adapt_comments else temps["sms"]
        codec.tokenizer.save_pretrained(out / "tokenizer")
        FastModel.fit(as_messages(rows), cfg["seed"]).save(out / "fast")
        write_jsonl(out / "training-ids.jsonl", (dict(id=r["id"], source=s, target=r["target"])
                    for s, members in groups.items() for r in members))
        seal(out, dict(dataset_id=data.id, base=spec, labels_id=label_id, parent_artifact=parent,
                       max_tokens=cfg["max_tokens"], recipe=training_recipe, temperatures=temps,
                       sizes={s: len(members) for s, members in groups.items()}, best_epoch=best_epoch,
                       history=history, trainable_parameters=num_trainable, parameters=num_total,
                       device=torch.cuda.get_device_name(device), cuda=torch.version.cuda,
                       host_backed=os.environ.get("JEV_OFFLOAD_STUDENT") == "1",
                       packages={name: version(name) for name in ("torch", "transformers", "peft", "accelerate")}))


def mine(args, cfg):
    data = Dataset(args.data)
    ledger, label_id = load_ledger(args.governance, data)
    with output_directory(args.out) as out:
        meta = manifest_for(args.model)
        if meta["dataset_id"] != data.id or meta["labels_id"] != label_id or meta["parent_artifact"] is not None:
            raise ValueError("Mining requires a first-round model with the same dataset and governance")
        pool = training_labels(data.rows("feedback"), ledger, meta["recipe"])
        # An entirely filtered pool is a valid no-retrain outcome.
        probs = np.empty((0, 5))
        if pool:
            runtime = Runtime(args.model, manifest=meta)
            probs = probabilities(runtime.scores(pool, cfg["eval_batch_size"]), meta["temperatures"]["sms"])
        attempts = []
        for row, (risk, route), p in zip(pool, answers(probs).tolist(), probs, strict=True):
            risk_wrong, route_wrong = np.array([risk, route]) != row["target"]
            if risk_wrong or route_wrong:
                kind = "risk_and_route" if risk_wrong and route_wrong else ("risk" if risk_wrong else "route_only")
                confidence = float(p[risk] if risk_wrong else p[2 + route])
                attempts.append(dict(id=row["id"], family=row["family"], text=row["text"], sender=row["sender"],
                                     target=row["target"], predicted=[risk, route], kind=kind,
                                     confidence=confidence, high_confidence=confidence >= cfg["high_confidence"]))
        attempts.sort(key=lambda r: (r["kind"] == "route_only", -r["confidence"], r["id"]))
        selected, families = [], set()
        for item in attempts:
            if len(selected) == cfg["feedback_limit"]:
                break
            if item["family"] not in families:
                families.add(item["family"])
                selected.append(item["id"])
        write_jsonl(out / "errors.jsonl", attempts)
        info = dict(dataset_id=data.id, labels_id=label_id, parent_artifact=meta["artifact_id"], base=meta["base"],
                    recipe=meta["recipe"], admitted_pool=len(pool), errors=dict(Counter(r["kind"] for r in attempts)),
                    selected=selected)
        write_json(out / "selection.json", {**info, "selection_id": digest(info)})
