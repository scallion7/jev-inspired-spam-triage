import csv
import hashlib
import math

import numpy as np

from ..corpus import LABELS
from ..io import read_json
from .data import ROUTES, VERSION, route_label
from .deployment import latency_stats
from .evaluation import comparison, quantization_diff, read_jsonl, rule_predictions, rule_temperature, summarize
from .governance import counts


def verify(directory):
    def require(condition, name):
        if not condition:
            raise ValueError(f"Decision run verification failed: {name}")

    def csv_rows(name):
        with (directory/name).open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    def close_metrics(actual, recorded, tag):
        require(set(actual) == set(recorded), tag)
        for key, v in actual.items():
            require(recorded[key] == v if v is None else math.isclose(recorded[key], v, rel_tol=1e-8, abs_tol=1e-10),
                    f"{tag} {key}")

    r = read_json(directory/"report"/"metrics.json")
    frozen = read_json(directory/"frozen.json")
    require(r["config"] == frozen["config"] and r["delivery"] == frozen["delivery"] and
            r["policy"] == frozen["policy"] == VERSION, "frozen settings")
    ledger = csv_rows("governance.csv")
    by_id = {row["id"]: row for row in ledger}
    require(len(ledger) == len(by_id) and
            hashlib.sha256((directory/"governance.csv").read_bytes()).hexdigest() == r["governance_sha256"],
            "governance IDs and fingerprint")
    require(counts(ledger) == r["governance"], "governance counts")
    if "rule_temperature" in frozen:
        require(math.isclose(rule_temperature(ledger), frozen["rule_temperature"]) and
                math.isclose(frozen["rule_temperature"], r["rule_temperature"]), "validation-only rule calibration")
    if "family" in ledger[0]:
        family_owner = {}
        for row in ledger:
            ownership = (row["split"], row["fold"])
            require(family_owner.setdefault(row["family"], ownership) == ownership, "split and OOF family isolation")
    expected_variants = {f"lora_{d}L" for d in frozen["config"]["depths"]}
    for name, spec in frozen.get("adapters", {}).items():
        path=directory/"adapters"/f"{name}.safetensors"
        require(name in expected_variants and hashlib.sha256(path.read_bytes()).hexdigest()==spec["sha256"] and
                path.stat().st_size==spec["bytes"], "adapter fingerprint")
    if "adapters" in frozen:
        require(set(frozen["adapters"]) == expected_variants,"adapter coverage")
    returned = csv_rows("returned-cases.csv")
    pool = {row["id"] for row in ledger if row["split"] == "feedback"}
    require([row["id"] for row in returned] == sorted(pool), "feedback pool and ordering")
    for event in returned:
        source = by_id[event["id"]]
        label = source["final_label"] if source["status"] == "adjudicated" else source["original"]
        require(event["source_risk"] == str(LABELS.index(label)) and event["status"] == source["status"],
                "feedback reference label and governance status")
    errors = [row for row in returned if row["source_risk"] != row["risk_pred"] or row["source_route"] != row["route_pred"]]
    selected = {row["id"] for row in errors[:r["config"]["feedback_limit"]]}
    admitted = {key for key in selected if by_id[key]["final_label"]}
    require({row["id"] for row in returned if row["selected"] == "True"} == selected and
            {row["id"] for row in returned if row["used_for_training"] == "True"} == admitted, "feedback selection")
    require(r["feedback"] == dict(pool=len(pool), observed_joint_errors=len(errors), selected=len(selected),
                                  admitted=len(admitted)), "feedback counts")
    expected_train = admitted | {row["id"] for row in ledger if row["split"] == "train" and row["final_label"]}
    train = csv_rows("training-rows.csv")
    require({row["id"] for row in train} == expected_train and len(train) == len(expected_train), "training isolation")
    for row in train:
        require(LABELS[int(row["risk"])] == by_id[row["id"]]["final_label"], "governed training label")
    for part in ("test", "external"):
        path = directory/part
        cases = read_jsonl(path/"cases.jsonl")
        ids = [c["id"] for c in cases]
        require(len(ids) == len(set(ids)) and set(ids) == {x["id"] for x in ledger if x["split"] == part},
                f"{part} coverage")
        for case in cases:
            row = by_id[case["id"]]
            y = LABELS.index(row["final_label"] if row["status"] == "adjudicated" else row["original"])
            require(case["target"] == [y, route_label(y, case["sender"])], f"{part} gold")
        canonical = {}
        variants = expected_variants | {"base_mlm","before_feedback","int8"}
        if "rule_temperature" in frozen:
            variants.add("word_lr_rule")
            scores = rule_predictions(cases, by_id, frozen["rule_temperature"])
            close_metrics(summarize([c["target"] for c in cases], [scores]), r["metrics"][part]["word_lr_rule"], "rule baseline")
        require(set(r["metrics"][part]) == variants, "variant coverage")
        for name, stats in r["metrics"][part].items():
            preds = read_jsonl(path/f"{name}.jsonl")
            close_metrics(comparison(cases, preds), stats, f"{part}/{name}")
            if name in (r["delivery"], "int8"):
                by_case = {p["id"]: p for p in preds if p["order"] == 0}
                canonical[name] = np.asarray([[by_case[i][field][label] for field, names in
                                               (("risk", LABELS), ("route", ROUTES)) for label in names] for i in ids])
        diff = quantization_diff(canonical[r["delivery"]], canonical["int8"], np.asarray([c["target"] for c in cases]))
        close_metrics(diff, r["quantization"][part], f"{part} export parity")
    manifest = read_json(directory/"export"/"manifest.json")
    require(manifest == r["export"] and manifest["temperatures"] == frozen["temperatures"][r["delivery"]],
            "export manifest and calibration")
    timings = read_json(directory/"request-times.json")
    require(set(manifest["artifacts"]) == {"fp32","int8"},"export coverage")
    for name, spec in manifest["artifacts"].items():
        p = directory/"export"/f"{name}.pt"
        require(p.stat().st_size == spec["bytes"] and hashlib.sha256(p.read_bytes()).hexdigest() == spec["sha256"],
                f"{name} artifact")
        close_metrics(latency_stats(timings[name]), r["single_request"][name], f"{name} latency")
    http = directory/"report"/"http-benchmark.json"
    if http.exists():
        extra = read_json(http)
        require(extra["export"] == manifest, "HTTP benchmark artifact identity")
        for s in extra["scenarios"]:
            measured = latency_stats(s["elapsed_ms"])
            close_metrics(measured, {k:s[k] for k in measured}, "HTTP request percentiles")
            require(math.isclose(s["requests"]/s["wall_seconds"], s["throughput_rps"]), "HTTP throughput")
    return f"Verified {len(train)} admitted training rows, {len(pool)} feedback rows, both held-out sets and both exports."
