from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import softmax

from ..assets import model_assets
from ..expert import cpu_setup
from ..io import read_json
from .data import state
from .evaluation import comparison, policy_probabilities, read_jsonl, temperature
from .model import Codec, logits
from .revision import PER_VIDEO, PRIMARY, SOURCE_ONLY, SUPPORT_DRAWS, load_adapter
from .revision_data import (csv_rows, feedback_selection, fingerprint, reference_messages, reference_partition,
                            video_metadata, video_split)
from .revision_report import PRIOR, canonical, measures, paired, prior_audit


def verify_revision(directory, cache, reference=None):
    def check(test, what):
        if not test:
            raise ValueError(f"Revision verification failed: {what}")

    config = read_json(directory/"revision.json")
    cfg = config["config"]
    report = read_json(directory/"report"/"metrics.json")
    protocol = {k:v for k,v in config.items() if k != "models"}
    check(protocol == report["protocol"] == read_json(directory/"protocol.json"), "frozen settings")
    reference = Path(reference) if reference else directory/read_json(directory/"reference.json")["path"]
    check(fingerprint(reference/"report"/"metrics.json") == config["source_report_sha256"],"original report")
    source_info = read_json(reference/"report"/"metrics.json")
    check(source_info["governance_sha256"] == fingerprint(reference/"governance.csv"),"source governance")
    check(cfg == source_info["config"] and config["primary"]==PRIMARY and
          config["unique_support_per_video"]==PER_VIDEO and config["support_draws_per_epoch"]==SUPPORT_DRAWS,
          "reference training configuration")
    ledger = {r["id"]:r for r in csv_rows(reference/"governance.csv")}
    source_training = csv_rows(reference/"training-rows.csv")
    initial = {r["id"] for r in source_training if r["source"]=="train"}
    old = {r["id"] for r in source_training if r["source"]=="return"}
    validation = {k for k,row in ledger.items() if row["split"]=="validation"}
    cases = {p:read_jsonl(directory/p/"cases.jsonl") for p in ("test","external_all","external")}
    check(cases["test"]==read_jsonl(reference/"test"/"cases.jsonl") and
          cases["external_all"]==read_jsonl(reference/"external"/"cases.jsonl"),"source case identity and gold")
    metadata = video_metadata(cache,cases["external_all"])
    support, valid, hold = video_split(cases["external_all"],metadata,cfg["seed"],PER_VIDEO)
    saved = read_jsonl(directory/"video-splits.jsonl")
    check(len(saved)==len(metadata) and {s["id"] for s in saved}==set(metadata),"video inventory")
    families = {c["id"]:c["family"] for c in cases["external_all"]}
    for r in saved:
        k = r["id"]
        role = "support" if k in support else "calibration" if k in valid else "test" if k in hold else "unused"
        check(r == dict(id=k,family=families[k],role=role,support_video=support.get(k),**metadata[k]),"video selection")
    check(Counter(s["role"] for s in saved)==report["video_counts"],"video counts")
    check(cases["external"]==[r for r in cases["external_all"] if r["id"] in hold],"held-out videos")
    for left,right in ((set(support),valid),(set(support),hold),(valid,hold)):
        check({a for k in left for a in metadata[k]["authors"]}.isdisjoint(
              {a for k in right for a in metadata[k]["authors"]}),"author isolation")
        check({families[k] for k in left}.isdisjoint({families[k] for k in right}),"template isolation")
    picks = {}
    cpu_setup(cfg["cpu_threads"])
    checkpoint = model_assets(cache,mini=True)
    codec = Codec(checkpoint/"vocab.txt",cfg["text_tokens"],risk_only=True)
    messages = reference_messages(reference,cache)
    pool = reference_partition(messages,ledger,"feedback")
    first = config["models"][SOURCE_ONLY[0]]
    model = load_adapter(directory/"adapters"/f"{SOURCE_ONLY[0]}.safetensors",first,checkpoint,codec)
    z = logits(model,codec,[state(r) for r in pool],cfg["batch"])
    queues = feedback_selection(pool,softmax(z/first["temperature"],axis=1)[:,1],ledger,len(old),cfg["seed"])
    for strategy in ("uncertain","random"):
        queue = csv_rows(directory/f"feedback-{strategy}.csv")
        expected = queues[strategy]
        check([r["id"] for r in queue]==[r["id"] for r in expected] and
              np.allclose([float(r["p_spam"]) for r in queue],[r["p_spam"] for r in expected]),"blind ranking")
        keys = [r["id"] for r in queue]
        taken = {r["id"] for r in queue if r["admitted"]=="True"}
        check(len(keys)==len(set(keys)) and len(taken)==len(old) and
              all(ledger[k]["split"]=="feedback" for k in keys),"feedback budget and pool")
        for event in queue:
            src = ledger[event["id"]]
            actual = src["final_label"] if src["status"]=="adjudicated" else src["original"]
            check(src["status"]==event["status"] and src["final_label"]==event["training_label"]
                  and actual==event["reference"] and (event["admitted"]=="True")==bool(src["final_label"]),"feedback governance")
        recorded = report["feedback_selection"][strategy]
        errors = sum(r["admitted"] and (r["p_spam"]>.5)!=(r["reference"]=="spam") for r in expected)
        check(recorded==dict(examined=len(queue),admitted=len(taken),reference_risk_errors=int(errors)),"feedback outcomes")
        picks[strategy] = taken
    train = csv_rows(directory/"fit-rows.csv")
    targets = dict(zip(SOURCE_ONLY,(initial, initial|old, initial|picks["random"], initial|picks["uncertain"])))
    targets["word_active_feedback"] = targets[SOURCE_ONLY[3]]
    targets[PRIMARY] = targets[SOURCE_ONLY[3]] | set(support)
    targets["word_comment_adapted"] = targets[PRIMARY]
    check(set(config["models"])==set(targets)=={r["variant"] for r in train},"training arm coverage")
    for name, expected in targets.items():
        adapted = name in (PRIMARY,"word_comment_adapted")
        arm = [r for r in train if r["variant"]==name]
        check(len(arm)==len(expected) and {r["id"] for r in arm}==expected,"fit row isolation")
        check(all(int(r["draws_per_epoch"])==(SUPPORT_DRAWS if r["id"] in support else 1) for r in arm),
              "matched training exposure")
        spec = config["models"][name]
        check(len(arm)==spec["unique_fit_rows"] and sum(int(r["draws_per_epoch"]) for r in arm)==spec["effective_rows"],
              "model training size")
        cal = csv_rows(directory/"calibration"/f"{name}.csv")
        expected_cal = validation | (valid if adapted else set())
        check(len(cal)==len(expected_cal) and {r["id"] for r in cal}==expected_cal and expected.isdisjoint(expected_cal),
              "calibration isolation")
        for row in cal:
            src = ledger[row["id"]]
            label = src["final_label"] if src["status"]=="adjudicated" else src["original"]
            check(int(row["risk"])==int(label=="spam"),"calibration labels")
        scores = np.array([[float(r["ham_logit"]),float(r["spam_logit"])] for r in cal])
        check(np.isclose(temperature(scores,[int(r["risk"]) for r in cal]),spec["temperature"]),"calibration temperature")
        if "sha256" in spec:
            check(spec["sha256"]==fingerprint(directory/"adapters"/f"{name}.safetensors"),"trained adapter")
    all_arrays = {}
    for part, rows in cases.items():
        models = report["metrics"][part]
        available = set(targets) | set(PRIOR) | {name+"_policy" for name in PRIOR[:3]}
        if part=="external_all":
            available -= {PRIMARY,"word_comment_adapted"}
        check(set(models)==available,"comparable scoring arms")
        arrays = {}
        for name,stats in models.items():
            path = directory/part/f"{name}.jsonl"
            preds = read_jsonl(path)
            check(len(preds)==len(rows) and all(p["order"]==0 for p in preds),"canonical prediction count")
            comparison(rows,preds)
            arrays[name] = canonical(path,rows)
            computed = measures(rows,arrays[name],cfg["high_confidence"])
            check(stats == computed,f"{part}/{name} metrics")
            if name in PRIOR:
                source = reference/("test" if part=="test" else "external")/f"{name}.jsonl"
                check(np.array_equal(canonical(source,rows), arrays[name]),"original predictions")
            else:
                constrained = policy_probabilities(arrays[name][:,:2],[r["sender"] for r in rows])
                check(np.allclose(constrained,arrays[name],rtol=0,atol=1e-7),"executable delivery policy")
        for name in PRIOR[:3]:
            check(np.array_equal(arrays[name][:,:2],arrays[name+"_policy"][:,:2]),"fixed-score policy ablation")
        for key,stats in report["paired"][part].items():
            left,right = key.split("__")
            check(paired(rows,arrays[left],arrays[right],cfg["seed"])==stats,"paired gains and losses")
        all_arrays[part] = arrays
    diagnosis = report["diagnosis"]
    with TemporaryDirectory() as temp:
        audit_path = Path(temp)
        expected = prior_audit(reference,audit_path,messages,ledger,cases,all_arrays,cfg["high_confidence"])
        for key in expected:
            if key != "changed_sms_slices" or key in diagnosis:
                check(diagnosis.get(key)==expected[key],"prior case diagnosis")
        names = ["prior-high-confidence-risk-errors.csv"]
        if "changed_sms_slices" in diagnosis:
            names.append("prior-feedback-changes.csv")
        for name in names:
            check(fingerprint(audit_path/name)==fingerprint(directory/name),"per-case diagnosis ledger")
    if "held_prior_high_fn" in diagnosis:
        y = np.array([r["target"][0] for r in cases["external"]])
        missed = (y==1) & (all_arrays["external"]["lora_4L"][:,0]>=cfg["high_confidence"])
        new = all_arrays["external"][PRIMARY][missed,0]
        check(diagnosis["held_prior_high_fn"]==dict(n=len(new),now_caught=int((new<.5).sum()),
              still_high_fn=int((new>=cfg["high_confidence"]).sum())),"previous high-confidence misses")
    manifest = read_json(directory/"export"/"manifest.json")
    check(manifest.get("risk_only") and manifest["temperatures"]==[config["models"][PRIMARY]["temperature"]],
          "deployed scoring protocol")
    for precision in ("fp32","int8"):
        check(fingerprint(directory/"export"/f"{precision}.pt")==manifest["artifacts"][precision]["sha256"],
              "deployment fingerprint")
    return (f"Verified {len(targets)} fitted variants, {len(old)} admitted rows per feedback arm, "
            f"{len(support)} labeled support comments and {len(hold)} held-out comments.")
