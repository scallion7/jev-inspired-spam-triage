"""Capture calibrated development probabilities and warm inference timings, without holdout access."""
import argparse
import gc
from pathlib import Path
from time import perf_counter

import torch

from risk_funnel.decision.evaluation import probabilities
from risk_funnel.fast import FastModel
from risk_funnel.io import read_json, write_json
from risk_funnel.llm.data import Dataset, digest
from risk_funnel.llm.model import Runtime, manifest_for


def timed(call):
    torch.cuda.synchronize()
    start = perf_counter()
    result = call()
    torch.cuda.synchronize()
    return result, perf_counter() - start


def capture(data, path, meta, precision, batch, out):
    key = dict(dataset_id=data.id, artifact_id=meta["artifact_id"], precision=precision, batch_size=batch)
    if out.exists():
        existing = read_json(out)
        checksum = existing.pop("scores_id")
        if checksum != digest(existing) or any(existing[k] != v for k, v in key.items()):
            raise ValueError(f"Different development run at {out}")
        return
    runtime = Runtime(path, precision, manifest=meta)
    fast = FastModel.load(path / "fast")
    result = dict(**key, device=torch.cuda.get_device_name(), uuid=str(torch.cuda.get_device_properties(0).uuid),
                  torch=str(torch.__version__), cuda=torch.version.cuda)
    for split, domain in (("validation", "sms"), ("video_calibration", "comments")):
        if domain == "comments" and not meta["recipe"]["adapt_comments"]:
            continue
        rows = data.rows(split)
        temps = meta["temperatures"][domain]
        runtime.scores(rows[:batch], batch)
        fast.scores([rows[0]["text"]])
        _, fast_seconds = timed(lambda: [fast.scores([r["text"]])[0] for r in rows])
        torch.cuda.reset_peak_memory_stats()
        p, seconds = timed(lambda: probabilities(runtime.scores(rows, batch), temps))
        result[split] = dict(ids=[r["id"] for r in rows], spam=p[:, 1].tolist(),
                             fast_seconds=fast_seconds, expert_seconds=seconds,
                             peak_bytes=torch.cuda.max_memory_allocated())
        print(precision, split, len(rows), "seconds", round(seconds, 3), flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, dict(**result, scores_id=digest(result)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--batch", default=4, type=int)
    parser.add_argument("--precision", choices=("bf16", "int4", "fp8"), nargs="+", default=["bf16", "int4"])
    args = parser.parse_args()
    data, meta = Dataset(args.data), manifest_for(args.model)
    if data.id != meta["dataset_id"] or args.batch < 1:
        parser.error("Expected matching dataset and positive batch size")
    for precision in args.precision:
        dest = args.model.with_name(args.model.name + "-validation") / f"scores-{precision}.json"
        capture(data, args.model, meta, precision, args.batch, dest)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
