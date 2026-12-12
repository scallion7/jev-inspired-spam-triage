"""Train and evaluate smaller students on the same admitted data as the 9B control."""
import argparse
import os
from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace

from risk_funnel.llm.__main__ import config
from risk_funnel.llm.data import Dataset, model_record
from risk_funnel.llm.evaluate import canonical, compare, eval_report
from risk_funnel.llm.model import manifest_for
from risk_funnel.io import read_json
from risk_funnel.llm.train import train, recipe

REVISIONS = {"2b": "15852e8c16360a2fea060d615a32b45270f8a8fc",
             "4b": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"}


def share_inputs(path, reference, meta, ref):
    """Keep one physical copy of byte-identical frozen files on the same volume."""
    for name, stamp in meta["files"].items():
        if not (name.startswith(("tokenizer/", "fast/")) or name == "training-ids.jsonl"):
            continue
        source, target = reference / name, path / name
        if (ref["files"].get(name) == stamp and source.is_file() and not source.samefile(target)
                and source.read_bytes() == target.read_bytes()):
            with TemporaryDirectory(dir=target.parent) as temp:
                link = Path(temp) / target.name
                os.link(source, link)
                link.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/gpu2"))
    parser.add_argument("--reference", default="governed-9b-adapted")
    parser.add_argument("--governance", default="labels-strict")
    parser.add_argument("--size", choices=REVISIONS, required=True)
    parser.add_argument("--config", type=Path, default=Path("llm.json"))
    parser.add_argument("--micro-batch", type=int)
    parser.add_argument("--train-only", action="store_true")
    args = parser.parse_args()
    root, size = args.run, args.size
    ref = model_record(root / args.reference)
    data = Dataset(root / "data")
    cfg = config(args.config)
    adapted = ref["recipe"]["adapt_comments"]
    if (ref["recipe"] != recipe(cfg, adapted) or ref["dataset_id"] != data.id or ref["parent_artifact"]
            or not ref["base"]["model"].lower().endswith("9b")):
        raise ValueError("Expected a first-round 9B reference with matching recipe and data")
    n = cfg["batch_size"] * cfg["gradient_accumulation"]
    if args.micro_batch is None:
        args.micro_batch = max(i for i in range(1, min(16, n)+1) if n % i == 0)
    if not 0 < args.micro_batch <= n or n % args.micro_batch:
        parser.error("Micro-batch must divide the reference optimizer batch size")
    cfg.update(student=dict(model="Qwen/Qwen3.5-" + size.upper(), revision=REVISIONS[size]),
               batch_size=args.micro_batch, gradient_accumulation=n // args.micro_batch, eval_batch_size=16)
    path = root / ("governed-" + size + ("-adapted" if adapted else ""))
    if not path.exists():
        print(f"Fitting {size}, micro-batch {args.micro_batch}, optimizer batch {n}", flush=True)
        train(SimpleNamespace(data=data.directory, governance=root / args.governance, out=path,
                              adapt_comments=adapted, feedback=None), cfg)
    meta = manifest_for(path)
    if (meta["recipe"] != recipe(cfg, adapted) or meta["parent_artifact"] or meta["labels_id"] != ref["labels_id"]
            or meta["dataset_id"] != ref["dataset_id"]
            or meta["files"]["training-ids.jsonl"] != ref["files"]["training-ids.jsonl"]):
        raise ValueError("Control must have matching labels and ordered training IDs")
    share_inputs(path, root / args.reference, meta, ref)
    print("Verified training cohort", meta["sizes"], flush=True)
    if args.train_only:
        return
    for split in ("test", "video_holdout"):
        dest = root / (path.name + "-" + split)
        if not dest.exists():
            eval_report(SimpleNamespace(data=data.directory, split=split, model=path, out=dest, precision="bf16"), cfg)
        report, _, _ = canonical(dest, data, split)
        if report["artifact_id"] != meta["artifact_id"] or report["precision"] != "bf16":
            raise ValueError("Mismatched saved evaluation")
        right = root / (args.reference + "-" + split)
        reference, _, _ = canonical(right, data, split)
        if reference["artifact_id"] != ref["artifact_id"] or reference["precision"] != "bf16":
            raise ValueError("Mismatched reference evaluation")
        delta = root / ("governed-" + size + "-vs-9b-" + split)
        if not delta.exists():
            compare(SimpleNamespace(data=data.directory, split=split, left=dest, right=right, out=delta), cfg)
        saved = read_json(delta / "comparison.json")
        if (saved["left"], saved["right"], saved["split"]) != (meta["artifact_id"], ref["artifact_id"], split):
            raise ValueError("Different saved comparison")
        print(size, split, report["decision"]["joint_accuracy"], "9B - student",
              saved["joint_accuracy_delta"], saved["joint_delta_95pct_by_family"], flush=True)


if __name__ == "__main__":
    main()
