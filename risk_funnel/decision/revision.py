"""Risk-only LoRA with an explicit delivery policy and controlled feedback comparisons."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import softmax

from ..assets import MINI_REVISION, model_assets
from ..corpus import Message
from ..expert import cpu_setup
from ..fast import FastModel
from ..io import read_json, write_csv, write_json
from .data import VERSION, state
from .deployment import export
from .evaluation import read_jsonl, temperature, write_jsonl
from .governance import accepted
from .model import Codec, DecisionModel, logits, train
from .revision_data import (csv_rows, feedback_selection, fingerprint, reference_messages,
                            reference_partition, video_metadata, video_split)


PER_VIDEO = 128
SUPPORT_DRAWS = 3
PRIMARY = "risk_comment_adapted"
SOURCE_ONLY = ("risk_no_feedback", "risk_original_feedback", "risk_random_feedback", "risk_active_feedback")


def word_logits(model, rows):
    spam = model.scores([r.text for r in rows])
    return np.log(np.column_stack((1 - spam, spam)).clip(1e-15, 1))


def load_adapter(path, spec, checkpoint, codec):
    if fingerprint(path) != spec["sha256"]:
        raise ValueError("Revised adapter fingerprint mismatch")
    return DecisionModel(checkpoint, codec, 4, spec["rank"]).load_adapter(path)


def train_revision(reference, cache, out):
    from .verify import verify

    verify(reference)
    cfg = read_json(reference/"frozen.json")["config"]
    for required in ("lora_4L", "lora_2L", "before_feedback", "word_lr_rule"):
        if not (reference/"external"/f"{required}.jsonl").is_file():
            raise ValueError("The revision requires the full original two- and four-layer reference run")
    cpu_setup(cfg["cpu_threads"])
    checkpoint = model_assets(cache, mini=True)
    codec = Codec(checkpoint/"vocab.txt", cfg["text_tokens"], risk_only=True)
    ledger = {r["id"]: r for r in csv_rows(reference/"governance.csv")}
    messages = reference_messages(reference,cache)
    members = csv_rows(reference/"training-rows.csv")
    original = accepted([messages[r["id"]] for r in members if r["source"] == "train"], ledger)
    returned = accepted([messages[r["id"]] for r in members if r["source"] == "return"], ledger)
    pool = reference_partition(messages,ledger,"feedback")
    valid_sms = reference_partition(messages,ledger,"validation")
    external = read_jsonl(reference/"external"/"cases.jsonl")
    meta = video_metadata(cache, external)
    support, calibration, hold = video_split(external, meta, cfg["seed"], PER_VIDEO)
    comments = {c["id"]: Message(c["id"], c["text"], c["target"][0], c["family"]) for c in external}
    support_rows = [comments[k] for k in sorted(support)]
    valid_comments = [comments[k] for k in sorted(calibration)]
    split_rows = []
    for key, info in meta.items():
        role = "support" if key in support else "calibration" if key in calibration else "test" if key in hold else "unused"
        split_rows.append(dict(id=key, family=comments[key].family, role=role, support_video=support.get(key),
                               **info))
    write_jsonl(out/"video-splits.jsonl", split_rows)
    spec = dict(policy=VERSION, checkpoint=MINI_REVISION, config=cfg, unique_support_per_video=PER_VIDEO,
                support_draws_per_epoch=SUPPORT_DRAWS, feedback_budget=len(returned), primary=PRIMARY,
                source_report_sha256=fingerprint(reference/"report"/"metrics.json"), models={})
    write_json(out/"protocol.json", {k:v for k,v in spec.items() if k != "models"})
    (out/"adapters").mkdir()
    (out/"calibration").mkdir()
    fit_rows = []

    def record_fit(name, rows, validation, scores, stats):
        temp = temperature(scores, np.array([r.label for r in validation], dtype=int))
        write_csv(out/"calibration"/f"{name}.csv", ("id","risk","ham_logit","spam_logit"),
                  (dict(id=r.id, risk=r.label, ham_logit=z[0], spam_logit=z[1]) for r,z in zip(validation,scores)))
        uses = Counter(r.id for r in rows)
        fit_rows.extend(dict(variant=name, id=k, draws_per_epoch=n) for k,n in sorted(uses.items()))
        spec["models"][name] = dict(temperature=temp, unique_fit_rows=len(uses), effective_rows=len(rows), **stats)

    def fit_neural(name, rows, validation):
        print(f"Training {name} ({len(rows)} rows per epoch)", flush=True)
        model, history = train(rows, checkpoint, codec, 4, cfg)
        path = out/"adapters"/f"{name}.safetensors"
        model.save_adapter(path)
        z = logits(model, codec, [state(r) for r in validation], cfg["batch"])
        record_fit(name, rows, validation, z, dict(rank=cfg["lora_rank"], sha256=fingerprint(path), training=history))
        return model

    first = fit_neural(SOURCE_ONLY[0], original, valid_sms)
    p = softmax(logits(first, codec, [state(r) for r in pool], cfg["batch"]) /
                spec["models"][SOURCE_ONLY[0]]["temperature"], axis=1)[:,1]
    logs = feedback_selection(pool, p, ledger, len(returned), cfg["seed"])
    picks = {}
    for mode, queue in logs.items():
        write_csv(out/f"feedback-{mode}.csv", queue[0].keys(), queue)
        ids = sorted(row["id"] for row in queue if row["admitted"])
        picks[mode] = accepted([messages[key] for key in ids], ledger)
    targeted = original + picks["uncertain"]
    mixed = targeted + support_rows * SUPPORT_DRAWS
    mixed_validation = valid_sms + valid_comments
    fit_neural(SOURCE_ONLY[1], original + returned, valid_sms)
    fit_neural(SOURCE_ONLY[2], original + picks["random"], valid_sms)
    fit_neural(SOURCE_ONLY[3], targeted, valid_sms)
    chosen = fit_neural(PRIMARY, mixed, mixed_validation)
    for name, rows, validation in (("word_active_feedback",targeted,valid_sms),
                                   ("word_comment_adapted",mixed,mixed_validation)):
        model = FastModel.fit(rows,cfg["seed"])
        model.save(out/name)
        record_fit(name,rows,validation,word_logits(model,validation),dict())
    write_csv(out/"fit-rows.csv", ("variant","id","draws_per_epoch"), fit_rows)
    temps = [spec["models"][PRIMARY]["temperature"]]
    export(chosen, codec, checkpoint, cfg, temps, [state(r) for r in valid_sms[:8]], out/"export")
    write_json(out/"revision.json", spec)
    from .revision_report import evaluate
    evaluate(reference, out, checkpoint, codec, messages, ledger)


def run_revision(reference, cache, output):
    if output.exists():
        raise ValueError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".risk-revision-") as temp:
        stage = Path(temp)
        train_revision(reference, cache, stage)
        stage.rename(output)
