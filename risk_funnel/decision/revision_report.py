from collections import Counter
import os
import re

import numpy as np
import torch
from scipy.special import softmax

from ..corpus import LABELS
from ..fast import FastModel
from ..io import read_json, write_csv, write_json
from .data import ROUTES, State, route_label
from .evaluation import (answers, export_errors, policy_probabilities, prediction_rows, read_jsonl,
                         summarize, write_jsonl)
from .model import Codec, logits
from .revision import PRIMARY, SOURCE_ONLY, load_adapter, word_logits
from .revision_data import csv_rows


PRIOR = ("before_feedback", "lora_2L", "lora_4L", "word_lr_rule")
PROMOTION = re.compile(r"\b(?:subscrib\w*|channel|check out|my cover|my music)\b", re.I)
VIEWS = re.compile(r"\bviews?\b", re.I)


def canonical(path, cases):
    rows = {r["id"]: r for r in read_jsonl(path) if r["order"] == 0}
    return np.array([[rows[c["id"]][head][label] for head,labels in (("risk",LABELS),("route",ROUTES))
                      for label in labels] for c in cases])


def measures(cases, p, threshold):
    y = np.array([c["target"] for c in cases])
    pred = answers(p)
    correct = pred == y
    risk_gold, risk_pred = y[:,0], pred[:,0]
    high = p[:,:2].max(1) >= threshold
    tn, fp, fn, tp = np.bincount(2*risk_gold + risk_pred, minlength=4)
    return dict(**summarize(y,[p]), joint_correct=int(correct.all(1).sum()), tn=int(tn), tp=int(tp), fp=int(fp),
                fn=int(fn), spam_recall=float(tp/max(tp+fn,1)), high_fn=int((high & (risk_gold > risk_pred)).sum()),
                high_fp=int((high & (risk_gold < risk_pred)).sum()), route_only=int((correct[:,0] & ~correct[:,1]).sum()),
                policy_violations=sum(int(a != route_label(r,c["sender"])) for c,(r,a) in zip(cases,pred)))


def paired(cases, before, after, seed):
    gold = np.asarray([c["target"] for c in cases])
    old, new = (np.all(answers(p) == gold, axis=1) for p in (before, after))
    gains, losses = int((new & ~old).sum()), int((old & ~new).sum())
    # Sample whole template families; keep paired predictions together in each draw.
    families, groups = np.unique([c["family"] for c in cases], return_inverse=True)
    net = np.bincount(groups, weights=new.astype(int)-old.astype(int))
    sizes = np.bincount(groups)
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(20):
        draw = rng.integers(len(families),size=(100,len(families)))
        deltas.extend(net[draw].sum(1)/sizes[draw].sum(1))
    return dict(gains=gains, losses=losses, delta=(gains-losses)/len(cases),
                family_bootstrap_95=np.quantile(deltas,[.025,.975]).tolist())


def prior_audit(reference, out, messages, ledger, cases, old, threshold):
    pool = csv_rows(reference/"returned-cases.csv")
    admitted = [r for r in pool if r["used_for_training"] == "True"]
    def composition(group):
        kinds = Counter()
        for r in group:
            risk = r["source_risk"] != r["risk_pred"]
            route = r["source_route"] != r["route_pred"]
            kinds["both" if risk and route else "risk_only" if risk else "route_only" if route else "correct"] += 1
        return dict(n=len(group), errors=dict(kinds),
                    blocked_ham=sum(r["source_risk"]=="0" and r["source_route"]=="2" for r in group))
    src = old["external_all"]["lora_4L"]
    rows = cases["external_all"]
    evidence, slices = [], Counter()
    for c,p in zip(rows,src):
        risk = int(p[:2].argmax())
        if risk == c["target"][0] or p[risk] < threshold:
            continue
        side = "false_negative" if risk == 0 else "false_positive"
        cue = "promotion" if PROMOTION.search(c["text"]) else "view_counter" if VIEWS.search(c["text"]) and (
            "numtoken" in c["text"] or "phonetoken" in c["text"]) else "other"
        slices[f"{side}/{cue}"] += 1
        evidence.append(dict(id=c["id"],kind=side,slice=cue,reference=LABELS[c["target"][0]],predicted=LABELS[risk],
                             confidence=float(p[risk]),text=c["text"]))
    evidence.sort(key=lambda x: (-x["confidence"],x["id"]))
    fields = ("id","kind","slice","reference","predicted","confidence","text")
    write_csv(out/"prior-high-confidence-risk-errors.csv", fields, evidence)
    train_spam = [messages[k].text for k,r in ledger.items() if r["split"]=="train" and r["original"]=="spam"]
    external_spam = [c["text"] for c in rows if c["target"][0]==1]
    changed, slices_sms = [], Counter()
    before, after = (answers(old["test"][name]) for name in ("before_feedback","lora_2L"))
    for c,a,b in zip(cases["test"],before,after):
        gold = c["target"]
        if bool(np.all(a==gold)) == bool(np.all(b==gold)):
            continue
        outcome = "corrected" if np.all(b==gold) else "regressed"
        risk, route = LABELS[gold[0]], ROUTES[gold[1]]
        slices_sms[f"{outcome}/{c['sender']}/{risk}"] += 1
        changed.append(dict(id=c["id"], change=outcome, sender=c["sender"], risk_gold=risk, route_gold=route,
                            risk_before=LABELS[a[0]], route_before=ROUTES[a[1]], risk_after=LABELS[b[0]],
                            route_after=ROUTES[b[1]], text=c["text"]))
    write_csv(out/"prior-feedback-changes.csv",("id","change","sender","risk_gold","route_gold","risk_before",
              "route_before","risk_after","route_after","text"),changed)
    return dict(pool=composition(pool), admitted=composition(admitted),
                admitted_original_label_changes=sum(ledger[r["id"]]["final_label"] != ledger[r["id"]]["original"]
                                                     for r in admitted),
                high_confidence_slices=dict(slices), changed_sms_slices=dict(slices_sms),
                promotion_terms={n:dict(spam=len(texts), containing=sum(bool(PROMOTION.search(t)) for t in texts))
                                 for n,texts in (("sms_train",train_spam),("comments",external_spam))})


def evaluate(reference, out, checkpoint, codec, messages, ledger):
    spec = read_json(out/"revision.json")
    write_json(out/"reference.json", dict(path=os.path.relpath(reference.resolve(),out.resolve())))
    cfg = spec["config"]
    split = read_jsonl(out/"video-splits.jsonl")
    held = {s["id"] for s in split if s["role"]=="test"}
    comments = read_jsonl(reference/"external"/"cases.jsonl")
    cases = {"test":read_jsonl(reference/"test"/"cases.jsonl"), "external_all":comments,
             "external":[c for c in comments if c["id"] in held]}
    states, outputs = {}, {}
    for part, rows in cases.items():
        (out/part).mkdir()
        write_jsonl(out/part/"cases.jsonl",rows)
        states[part] = [State(c["id"], c["text"], c["sender"]) for c in rows]
        original = reference/("test" if part=="test" else "external")
        outputs[part] = {key:canonical(original/f"{key}.jsonl",rows) for key in PRIOR}
        for key in PRIOR[:3]:
            risk = outputs[part][key][:,:2]
            outputs[part][key+"_policy"] = policy_probabilities(risk,[s.sender for s in states[part]])

    for name, details in spec["models"].items():
        adapted = name in (PRIMARY,"word_comment_adapted")
        if name.startswith("word_"):
            model = FastModel.load(out/name)
        elif name == PRIMARY:
            model = torch.jit.load(str(out/"export"/"fp32.pt"), map_location="cpu").eval()
        else:
            model = load_adapter(out/"adapters"/f"{name}.safetensors",details,checkpoint,codec)
        for part in (("test","external") if adapted else ("test","external_all")):
            items = states[part]
            z = word_logits(model,items) if name.startswith("word_") else logits(model,codec,items,cfg["batch"])
            risk = softmax(z/details["temperature"],axis=1)
            outputs[part][name] = policy_probabilities(risk,[s.sender for s in items])
        if not adapted:
            keep = np.array([c["id"] in held for c in comments])
            outputs["external"][name] = outputs["external_all"][name][keep]

    report = dict(metrics={}, paired={}, protocol=read_json(out/"protocol.json"))
    for part, models in outputs.items():
        items = cases[part]
        report["metrics"][part] = {n:measures(items,p,cfg["high_confidence"]) for n,p in models.items()}
        for name, p in models.items():
            write_jsonl(out/part/f"{name}.jsonl",prediction_rows(states[part],[p]))
        pairs = [("before_feedback","lora_2L"), ("word_lr_rule","lora_4L"),
                 ("lora_4L","lora_4L_policy"), (SOURCE_ONLY[0], SOURCE_ONLY[1]),
                 (SOURCE_ONLY[2], SOURCE_ONLY[3])]
        if part != "external_all":
            pairs += [(SOURCE_ONLY[3],PRIMARY), ("lora_4L",PRIMARY), ("word_comment_adapted",PRIMARY)]
            export_errors(items,list(prediction_rows(states[part],[models[PRIMARY]])),cfg["high_confidence"],
                          out/part/"revised-errors.csv")
        report["paired"][part] = {a+"__"+b:paired(items,models[a],models[b],cfg["seed"]) for a,b in pairs}
    report["diagnosis"] = prior_audit(reference,out,messages,ledger,cases,outputs,cfg["high_confidence"])
    held_gold = np.array([r["target"][0] for r in cases["external"]])
    old_ham = outputs["external"]["lora_4L"][:,0]
    new_ham = outputs["external"][PRIMARY][:,0]
    missed = (old_ham >= cfg["high_confidence"]) & (held_gold == 1)
    report["diagnosis"]["held_prior_high_fn"] = dict(
        n=int(missed.sum()), now_caught=int((new_ham[missed] < .5).sum()),
        still_high_fn=int((new_ham[missed] >= cfg["high_confidence"]).sum()))
    # Probe the observed number normalization on the frozen original model, after all fits.
    frozen = read_json(reference/"frozen.json")
    probe = [i for i,c in enumerate(comments) if "phonetoken" in c["text"] and VIEWS.search(c["text"])]
    if probe:
        original_codec = Codec(checkpoint/"vocab.txt", cfg["text_tokens"])
        old = load_adapter(reference/"adapters"/"lora_4L.safetensors", frozen["adapters"]["lora_4L"],
                           checkpoint,original_codec)
        probed_cases = [comments[i] for i in probe]
        new_inputs = [State(c["id"],c["text"].replace("phonetoken","numtoken"),c["sender"]) for c in probed_cases]
        changed = logits(old,original_codec,new_inputs,cfg["batch"])[:,:2]
        after = softmax(changed / frozen["temperatures"]["lora_4L"][0],axis=1)[:,1]
        before = outputs["external_all"]["lora_4L"][probe,1]
        labels = np.array([comments[i]["target"][0] for i in probe])
        report["diagnosis"]["view_counter_probe"] = dict(rows=len(probe),ham=int((labels==0).sum()),
            false_positives_before=int(((before>=.5)&(labels==0)).sum()),
            false_positives_after=int(((after>=.5)&(labels==0)).sum()),
            median_spam_probability_change=float(np.median(after-before)))
    report["video_counts"] = dict(Counter(s["role"] for s in split))
    report["feedback_selection"] = {}
    for mode in ("uncertain","random"):
        queue = csv_rows(out/f"feedback-{mode}.csv")
        admitted = [r for r in queue if r["admitted"] == "True"]
        report["feedback_selection"][mode] = dict(examined=len(queue), admitted=len(admitted),
            reference_risk_errors=sum((float(r["p_spam"])>.5) != bool(LABELS.index(r["reference"])) for r in admitted))
    (out/"report").mkdir()
    write_json(out/"report"/"metrics.json",report)
    from .revision_summary import render
    render(report,out/"report"/"REPORT.md")
