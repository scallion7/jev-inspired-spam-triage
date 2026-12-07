import hashlib
import importlib.metadata
import platform
from dataclasses import asdict
from time import perf_counter

import numpy as np
import torch

from ..assets import DATA_SHA, MINI_MODEL, MINI_REVISION, MODEL, REVISION
from ..corpus import split
from ..expert import cpu_setup
from ..io import write_csv, write_json
from .data import PERMUTATIONS, STANDARD, VERSION, YOUTUBE_SHA, incoming_cases, second_corpus, state, targets
from .deployment import Runtime, export, latency_stats
from .evaluation import (answers, option_names, prediction_rows, probabilities, quantization_diff, rule_predictions,
                         rule_temperature, summarize, temperatures, write_jsonl)
from .governance import accepted, adjudicate, counts, evaluation_labels, export_pending, govern, judge
from .model import Codec, DecisionModel, logits, train


def prepare(sms, cache, cfg, out, incoming=None, decisions=None, gold=None):
    parts = split(sms, cfg["seed"])
    external, audit = second_corpus(cache, sms)
    returned = incoming_cases(incoming, sms + external)
    if returned:
        write_csv(out/"incoming-cases.csv", ("id", "text", "sender", "risk", "reason"),
                  (dict(id=r.id, text=r.text, sender=r.sender, risk=r.label, reason=r.reason) for r in returned))
    parts["feedback"] = sorted(parts["feedback"] + returned, key=lambda r: r.id)
    ledger, pair = govern(parts, cfg)
    ledger += judge(external, pair, "external", cfg)
    messages = {r.id: r for r in [*sms, *returned, *external]}
    for name, roles in (("arbitration", {"train","feedback"}), ("evaluation-arbitration", {"validation","test","external"})):
        export_pending([r for r in ledger if r["split"] in roles], messages, out / f"{name}.csv")
    adjudicate(ledger, decisions, {"train","feedback"})
    adjudicate(ledger, gold, {"validation","test","external"})
    write_csv(out / "governance.csv", ledger[0].keys(), ledger)
    fields = ("id", "split", "policy_version", "reviewer", "reason", "rule_note")
    write_csv(out/"policy-feedback.csv", fields, ({k:r[k] for k in fields} for r in ledger
              if r["rule_note"] and r["split"] in ("train","feedback")))
    parts["external"] = external
    provenance = {key: hashlib.sha256(path.read_bytes()).hexdigest() if path else None for key, path in
                  (("incoming",incoming), ("arbitrations",decisions), ("evaluation_arbitrations",gold))}
    return parts, ledger, dict(external=audit, incoming=len(returned), input_files=provenance)


def evaluate(net, codec, rows, temps, batch, directory, name):
    states = [state(r) for r in rows]
    arrays = [probabilities(logits(net, codec, states, batch, order), temps) for order in (STANDARD, *PERMUTATIONS)]
    write_jsonl(directory / f"{name}.jsonl", prediction_rows(states, arrays))
    return summarize(targets(rows), arrays), arrays[0]


def run(parts, ledger, sources, checkpoints, cfg, out):
    from .report import render

    cpu_setup(cfg["cpu_threads"])
    delivery = cfg["delivery_depth"]
    pretrained = checkpoints[delivery]
    codec = Codec(pretrained / "vocab.txt", cfg["text_tokens"])
    decisions = {r["id"]: r for r in ledger}
    learning = accepted(parts["train"], decisions)
    valid = evaluation_labels(parts["validation"], decisions)
    vstates, vy = [state(r) for r in valid], targets(valid)
    print(f"Training on {len(learning)} governed SMS. Validation records: {len(valid)}.", flush=True)
    first, first_stats = train(learning, pretrained, codec, delivery, cfg)
    batch = cfg["batch"]
    pool = evaluation_labels(parts["feedback"], decisions)
    raw = logits(first, codec, [state(r) for r in pool], batch)
    pred = answers(probabilities(raw, (1., 1.)))
    gold = np.asarray(targets(pool))
    mistakes = [row for row, wrong in zip(pool, (pred != gold).any(1)) if wrong]
    selected = mistakes[:cfg["feedback_limit"]]
    added = accepted(selected, decisions)
    selected_ids, added_ids = {r.id for r in selected}, {r.id for r in added}
    write_csv(out / "returned-cases.csv", ("id", "source_risk", "source_route", "risk_pred", "route_pred",
                                          "selected", "status", "used_for_training"),
              (dict(id=r.id, source_risk=int(y[0]), source_route=int(y[1]), risk_pred=int(p[0]),
                    route_pred=int(p[1]), selected=r.id in selected_ids, status=decisions[r.id]["status"],
                    used_for_training=r.id in added_ids) for r,y,p in zip(pool,gold,pred)))
    training = learning + added
    write_csv(out / "training-rows.csv", ("id","source","risk"), (
        dict(id=r.id, source="return" if r.id in added_ids else "train", risk=r.label) for r in training))
    variants = {"base_mlm": DecisionModel(pretrained, codec, delivery, cfg["lora_rank"]).eval(),
                "before_feedback": first}
    history = {"before_feedback": first_stats}
    for depth in cfg["depths"]:
        name = f"lora_{depth}L"
        variants[name], history[name] = train(training, checkpoints[depth], codec, depth, cfg)
    chosen = f"lora_{delivery}L"
    temps, calibration = {}, {}
    adapters = {}
    (out/"adapters").mkdir()
    for name, model in variants.items():
        if name.startswith("lora_"):
            path = out/"adapters"/f"{name}.safetensors"
            model.save_adapter(path)
            adapters[name] = dict(depth=history[name]["layers"], rank=cfg["lora_rank"],
                                  sha256=hashlib.sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size)
        v = logits(model, codec, vstates, batch)
        temps[name] = temperatures(v, vy)
        calibration[name] = dict(before=summarize(vy,[probabilities(v, (1,1))])["ece"],
                                 after=summarize(vy,[probabilities(v, temps[name])])["ece"])
    # Same held-out validation requests and eager runtime for all capacity comparisons.
    requests = vstates[:cfg["latency_requests"]]
    for depth in cfg["depths"]:
        name = f"lora_{depth}L"
        net = variants[name]
        with torch.inference_mode():
            for s in requests[:10]:
                net(*codec.encode([s]))
            elapsed = []
            for s in requests:
                start = perf_counter()
                probabilities(net(*codec.encode([s])).numpy(), temps[name])
                elapsed.append((perf_counter()-start)*1000)
        history[name]["single_request"] = latency_stats(elapsed)
    rule_temp = rule_temperature(ledger)
    write_json(out / "frozen.json", dict(delivery=chosen, policy=VERSION, config=cfg, temperatures=temps,
                                        adapters=adapters, rule_temperature=rule_temp))
    write_jsonl(out/"validation-probes.jsonl", (asdict(s) for s in vstates[:8]))
    manifest, scripts = export(variants[chosen], codec, pretrained, cfg, temps[chosen], vstates, out/"export")
    variants[chosen] = scripts["fp32"]
    variants["int8"] = scripts["int8"]
    temps["int8"] = temps[chosen]
    metrics, parity = {}, {}
    for part in ("test", "external"):
        rows = evaluation_labels(parts[part], decisions)
        directory = out / part
        directory.mkdir()
        cases = [dict(**asdict(state(r)), target=list(y), family=r.family) for r,y in zip(rows, targets(rows))]
        write_jsonl(directory / "cases.jsonl", cases)
        write_jsonl(directory / "requests.jsonl", (dict(id=r.id, text=r.text, sender=state(r).sender,
                    order=i, options=option_names(order), policy_version=VERSION)
                    for i,order in enumerate((STANDARD,*PERMUTATIONS)) for r in rows))
        metrics[part], primary_arrays = {}, {}
        rules = rule_predictions(cases, decisions, rule_temp)
        metrics[part]["word_lr_rule"] = summarize(targets(rows), [rules])
        write_jsonl(directory/"word_lr_rule.jsonl", prediction_rows([state(row) for row in rows],[rules]))
        for name, net in variants.items():
            metrics[part][name], primary_arrays[name] = evaluate(net, codec, rows, temps[name], batch, directory, name)
        parity[part] = quantization_diff(primary_arrays[chosen], primary_arrays["int8"], np.asarray(targets(rows)))
    times = {}
    sample = [asdict(state(r)) for r in parts["test"][:cfg["latency_requests"]]]
    runtimes = {name: Runtime(out/"export", name) for name in scripts}
    observations = {name: [] for name in runtimes}
    for runtime in runtimes.values():
        for item in sample[:10]:
            runtime.decide(item)
    for i, item in enumerate(sample):
        for name in (("fp32","int8") if i % 2 == 0 else ("int8","fp32")):
            start = perf_counter()
            runtimes[name].decide(item)
            observations[name].append((perf_counter()-start)*1000)
    for name, values in observations.items():
        times[name] = latency_stats(values)
    write_json(out/"request-times.json", observations)
    report = dict(policy=VERSION, config=cfg, sources=dict(sms_sha256=DATA_SHA, youtube_sha256=YOUTUBE_SHA,
                  base=MODEL, revision=REVISION, larger_base=MINI_MODEL if 4 in cfg["depths"] else None,
                  larger_revision=MINI_REVISION if 4 in cfg["depths"] else None, **sources),
                  governance=counts(ledger), training=history,
                  feedback=dict(pool=len(pool), observed_joint_errors=len(mistakes), selected=len(selected), admitted=len(added)),
                  validation_ece=calibration, temperatures=temps, rule_temperature=rule_temp, metrics=metrics, quantization=parity,
                  export=manifest, single_request=times, delivery=chosen,
                  governance_sha256=hashlib.sha256((out/"governance.csv").read_bytes()).hexdigest(),
                  machine=dict(os=platform.system(), arch=platform.machine(), torch=importlib.metadata.version("torch")))
    directory = out/"report"
    directory.mkdir()
    write_json(directory/"metrics.json", report)
    render(report, directory)
    return report
