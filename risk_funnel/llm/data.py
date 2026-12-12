from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ..assets import ZIP_SHA, corpus_asset
from ..corpus import LABELS, Message, load_corpus, split
from ..decision.data import OPTIONS, VERSION, YOUTUBE_SHA, route_label, second_corpus, state
from ..decision.evaluation import read_jsonl, write_jsonl
from ..decision.revision_data import fingerprint, video_metadata, video_split
from ..io import read_json, write_json
from .prompt import PROMPT_VERSION


@contextmanager
def output_directory(path):
    """Publish a completed stage atomically. Independently runnable stages never overwrite a run."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Choose a new output directory: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=f".{path.name}-") as temp:
        work = Path(temp) / "result"
        work.mkdir()
        yield work
        work.rename(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def model_record(directory):
    info = read_json(directory / "model.json")
    if (digest({k: v for k, v in info.items() if k != "artifact_id"}) != info["artifact_id"]
            or info["policy"] != VERSION or info["prompt"] != PROMPT_VERSION
            or info["options"] != [list(pair) for pair in OPTIONS]):
        raise ValueError("Model manifest, prompt or decision schema differ from the saved checkpoint")
    return info


def checkpoint_files(directory):
    files = [directory / "head.safetensors", directory / "training-ids.jsonl"]
    for folder in ("adapter", "tokenizer", "fast"):
        files.extend(p for p in (directory / folder).rglob("*") if p.is_file() and p.name != "README.md")
    return {str(p.relative_to(directory)): fingerprint(p) for p in files}


def seal(directory, manifest):
    manifest = dict(manifest, files=checkpoint_files(directory), policy=VERSION,
                    prompt=PROMPT_VERSION, options=OPTIONS)
    write_json(directory / "model.json", {**manifest, "artifact_id": digest(manifest)})


def manifest_for(directory):
    info = model_record(directory)
    if info["files"] != checkpoint_files(directory):
        raise ValueError("Model files differ from the saved checkpoint")
    return info


def case(row):
    s = state(row)
    return dict(id=s.id, family=row.family, text=s.text, sender=s.sender,
                target=[row.label, route_label(row.label, s.sender)])


def prepare(cache, directory, cfg):
    sms, audit = load_corpus(corpus_asset(cache))
    parts = {name: [case(row) for row in rows] for name, rows in split(sms, cfg["seed"]).items()}
    external, external_audit = second_corpus(cache, sms)
    parts["external"] = [case(row) for row in external]
    metadata = video_metadata(cache, parts["external"])
    support, calibration, hold = video_split(parts["external"], metadata, cfg["seed"], cfg["support_per_video"])
    for name, keys in (("video_support", support), ("video_calibration", calibration), ("video_holdout", hold)):
        parts[name] = [r for r in parts["external"] if r["id"] in keys]
    with output_directory(directory) as out:
        files = {}
        for name, rows in parts.items():
            file = out / f"{name}.jsonl"
            write_jsonl(file, rows)
            files[name] = dict(sha256=fingerprint(file), count=len(rows))
        manifest = dict(policy=VERSION, seed=cfg["seed"], splits=files, sms=audit, comments=external_audit,
                        sms_archive=ZIP_SHA, comments_archive=YOUTUBE_SHA)
        write_json(out / "manifest.json", {**manifest, "dataset_id": digest(manifest)})


class Dataset:
    def __init__(self, directory):
        self.directory = directory
        self.meta = read_json(directory / "manifest.json")
        self.id = self.meta.pop("dataset_id")
        if self.meta["policy"] != VERSION or digest(self.meta) != self.id:
            raise ValueError("Data manifest does not match the policy or dataset fingerprint")

    def rows(self, name):
        info = self.meta["splits"][name]
        path = self.directory / f"{name}.jsonl"
        if fingerprint(path) != info["sha256"]:
            raise ValueError(f"Split has changed: {name}")
        return read_jsonl(path)


def labelled(rows, ledger, *, label_source="governed", soft_supervision=True):
    if label_source not in ("original", "governed"):
        raise ValueError("Unknown hard label source")
    result = []
    for row in rows:
        if ledger is None:
            result.append({**row, "teacher_spam": None})
            continue
        vote = ledger[row["id"]]
        if vote["final_label"]:
            risk = row["target"][0] if label_source == "original" else LABELS.index(vote["final_label"])
            soft = vote["teacher_spam"] if soft_supervision and vote["status"] != "adjudicated" else None
            result.append({**row, "target": [risk, route_label(risk, row["sender"])], "teacher_spam": soft})
    return result


def as_messages(rows):
    return [Message(r["id"], r["text"], r["target"][0], r["family"]) for r in rows]
