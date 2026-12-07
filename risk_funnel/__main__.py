import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from .assets import corpus_asset, model_assets
from .corpus import LABELS, load_corpus, normalize, split
from .fast import FastModel
from .feedback import export_queue, review_queue
from .io import read_json
from .routing import Policy, infer


DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "experiment.json"


def config(path):
    cfg = read_json(path)
    positive = ("review_size", "expert_epochs", "expert_batch", "cpu_threads", "window", "benchmark_repeats")
    if any(type(cfg[k]) is not int or cfg[k] < 1 for k in positive):
        raise ValueError("Training, review, benchmark and window sizes must be positive integers")
    budgets = cfg["budgets"]
    if (not all(0 <= x <= 1 for x in budgets) or 0 not in budgets or cfg["primary_budget"] not in budgets
            or len(set(budgets)) != len(budgets)):
        raise ValueError("Use distinct budgets in [0,1], including 0 and the primary budget")
    if not 2 <= cfg["max_tokens"] <= 512 or min(cfg["learning_rate"], cfg["error_weight"]) <= 0:
        raise ValueError("Invalid BERT sequence length, learning rate or feedback weight")
    if cfg["worker_cny_per_hour"] < 0:
        raise ValueError("Worker cost must be non-negative")
    return cfg


def predict(args):
    from .expert import Expert

    directory = args.run
    cfg, frozen = read_json(directory / "config.json"), read_json(directory / "policy.json")
    name = args.policy or frozen["primary"]
    if name not in frozen["policies"]:
        raise ValueError(f"Unknown policy. Available: {', '.join(frozen['policies'])}")
    policy = Policy(**frozen["policies"][name])
    if args.text is not None:
        inputs = [args.text]
    elif args.input == "-":
        inputs = sys.stdin.read().splitlines()
    else:
        inputs = Path(args.input).read_text(encoding="utf-8").splitlines()
    texts = [normalize(t) for t in inputs]
    if not texts or any(not t for t in texts):
        raise ValueError("Expected one non-empty SMS per line")
    fast = None if policy.expert_only else FastModel.load(directory / "fast")
    expert = Expert.load(directory / "expert", cfg) if policy.expert_only or policy.budget > 0 else None
    predicted, routed, scores = infer(texts, fast, expert, policy)
    for i, (label, via_expert, score) in enumerate(zip(predicted, routed, scores)):
        print(json.dumps(dict(line=i + 1, label=LABELS[label], stage="expert" if via_expert else "fast",
                              spam_score=round(float(score), 6),
                              threshold=policy.expert_cut if via_expert else policy.fast_cut)))


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate the SMS risk funnel locally")
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    commands = parser.add_subparsers(dest="command", required=True)
    from .decision.cli import register
    register(commands)
    commands.add_parser("fetch", help="Download and verify the public dataset and base model")
    review = commands.add_parser("review", help="Export a blind review queue with editable labels")
    review.add_argument("--out", type=Path, default=Path("review-queue.csv"))
    run = commands.add_parser("run", help="Train, freeze, benchmark and render an experiment")
    run.add_argument("--out", type=Path, help="New run directory (default: timestamp under runs/)")
    run.add_argument("--reviews", type=Path, help="Apply completed rows from a review CSV")
    prediction = commands.add_parser("predict", help="Score one SMS per line using a saved policy")
    prediction.add_argument("--run", type=Path, required=True)
    prediction.add_argument("--policy", help="Default: primary policy frozen during training")
    source = prediction.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--input", help="A UTF-8 text file, or - for stdin")
    verify = commands.add_parser("verify", help="Audit split isolation, feedback rows, test metrics and budget accounting")
    verify.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("XDG_CACHE_HOME", str(args.cache.resolve()))
    os.environ.setdefault("MPLCONFIGDIR", str(args.cache.resolve() / "matplotlib"))
    try:
        if args.command == "decision":
            from .decision.cli import handle
            return handle(args)
        if args.command == "predict":
            return predict(args)
        if args.command == "verify":
            from .verify import verify as verify_run
            print(verify_run(args.run))
            return
        archive = corpus_asset(args.cache)
        if args.command == "fetch":
            print(f"Verified {archive} and {model_assets(args.cache)}")
            return
        cfg = config(args.config)
        rows, cleaning = load_corpus(archive)
        parts = split(rows, cfg["seed"])
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        out = args.out or Path("runs") / timestamp
        if out.exists():
            raise ValueError(f"Output already exists: {out}. Choose a new path.")
        out.parent.mkdir(parents=True, exist_ok=True)
        if args.command == "review":
            base = FastModel.fit(parts["train"], cfg["seed"])
            queue = review_queue(parts["feedback"], base, cfg["review_size"])
            export_queue(queue, out)
            print(f"{len(queue)} review items: {out}")
            return
        from .pipeline import run_experiment

        weights = model_assets(args.cache)
        with TemporaryDirectory(dir=out.parent, prefix=".in-progress-") as tmp:
            staging = Path(tmp)
            run_experiment(parts, cleaning, weights, cfg, staging, args.reviews)
            staging.rename(out)
        print(f"Report: {out / 'report' / 'REPORT.md'}")
    except (OSError, ValueError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
