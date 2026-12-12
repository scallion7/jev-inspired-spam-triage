import argparse
import json
import math
import os
from pathlib import Path

from ..io import read_json


def config(path):
    cfg = read_json(path)
    for key in ("max_tokens", "vote_batch_size", "rank", "alpha", "epochs", "batch_size",
                "gradient_accumulation", "eval_batch_size", "feedback_limit", "support_per_video", "window",
                "timing_repeats"):
        if type(cfg.get(key)) is not int or cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if (not 0 <= cfg["distill_weight"] <= 1 or not 0 <= cfg["lora_dropout"] < 1 or
            not .5 <= cfg["confidence"] <= cfg["high_confidence"] <= 1 or
            not 0 < cfg["learning_rate"] < math.inf):
        raise ValueError("Invalid optimizer, distillation or confidence settings")
    budgets = cfg["budgets"]
    if (not {0, 1} <= set(budgets) or len(budgets) != len(set(budgets)) or
            not all(0 <= b <= 1 for b in budgets)):
        raise ValueError("Budget grid must include 0 and 1 and contain unique fractions in [0,1]")
    return cfg


def parser():
    p = argparse.ArgumentParser(description="Qwen message risk classification and action selection")
    p.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[2] / "llm.json")
    subs = p.add_subparsers(dest="action", required=True)
    commands = {name: subs.add_parser(name, help=help_text) for name, help_text in (
        ("prepare", "clean public data and create fixed experiment splits"),
        ("vote", "score training and feedback with a real instruct model"),
        ("govern", "apply automatic consensus filtering to teacher and reviewer ballots"),
        ("preflight", "check real adapter and head gradients on two training messages"),
        ("train", "fit a LoRA adapter and candidate head on one GPU"),
        ("mine", "rank feedback disagreements by error type and confidence"),
        ("evaluate", "score all test items and measure semantic flips under reordering"),
        ("validate", "score the trained domains on development data"),
        ("select-round", "select a training round from its saved development metrics"),
        ("budget-study", "select traffic on SMS validation and time the locked budget on held-out SMS"),
        ("compare", "pair two evaluation reports by item and semantic label"),
        ("compare-funnels", "compare paired BF16 and quantized routing costs and quality"),
        ("funnel", "run the budgeted GPU cascade and record actual latency and traffic"),
        ("predict", "predict a message using a trained checkpoint"),
        ("serve", "start the loopback HTTP decision service"))}
    commands["prepare"].add_argument("--cache", type=Path, default=Path(".cache"))
    for name in ("vote", "govern", "preflight", "train", "mine", "evaluate", "compare", "funnel",
                 "validate", "select-round", "budget-study"):
        commands[name].add_argument("--data", type=Path, required=True)
    for name, sub in commands.items():
        if name not in ("serve", "predict"):
            sub.add_argument("--out", type=Path, required=True)
    v = commands["vote"]
    v.add_argument("--role", choices=("teacher", "reviewer"), required=True)
    v.add_argument("--shard", action="store_true", help="place the judge across visible devices via Accelerate")
    v.add_argument("--gpu-memory-gib", type=int, help="per-visible-GPU placement budget for --shard")
    v.add_argument("--resume", action="store_true", help="retain and resume a validated prefix of ballot pairs")
    v.add_argument("--layer-group-rows", type=int, help="reuse offloaded Qwen weights across singleton ballots")
    g = commands["govern"]
    g.add_argument("--require-order-agreement", action="store_true",
                   help="skip samples if either judge flips or ties under A/B reordering")
    for role in ("teacher", "reviewer"):
        g.add_argument("--" + role, type=Path, required=True)
    g.add_argument("--adjudications", type=Path, help=argparse.SUPPRESS)
    for name in ("train", "mine"):
        group = commands[name].add_mutually_exclusive_group(required=True)
        group.add_argument("--governance", type=Path, help="governed labels and soft teacher scores")
        group.add_argument("--public-labels", action="store_true", help="use published labels for a supervised control")
    train = commands["train"]
    train.add_argument("--label-source", choices=("original", "governed"),
                       help="hard labels to use on governance-admitted SMS")
    train.add_argument("--soft-supervision", action=argparse.BooleanOptionalAction, default=None,
                       help="mix admitted teacher probabilities into the SMS risk loss")
    train.add_argument("--training-seed", type=int, help="override the fit seed on the existing frozen splits")
    for name in ("preflight", "train"):
        commands[name].add_argument("--student", help="dense Qwen3.5 Hugging Face ID or local checkpoint directory")
        commands[name].add_argument("--revision", help="student checkpoint revision, with --student")
    train.add_argument("--adapt-comments", action="store_true", help="include the isolated video support partition")
    train.add_argument("--feedback", type=Path, help="output directory of mine")
    for name in ("mine", "evaluate", "funnel", "predict", "serve", "validate", "budget-study"):
        commands[name].add_argument("--model", type=Path, required=True, help="trained artifact directory")
    for name in ("evaluate", "funnel", "predict", "serve"):
        commands[name].add_argument("--precision", choices=("bf16", "int4", "fp8"), default="bf16")
    for name in ("evaluate", "compare", "funnel"):
        commands[name].add_argument("--split", choices=("test", "external", "video_holdout"), default="test")
    for side in ("left", "right"):
        for name in ("compare", "compare-funnels"):
            commands[name].add_argument("--" + side, type=Path, required=True)
    commands["funnel"].add_argument("--cny-per-hour", type=float, help="whole worker rental rate in RMB per hour")
    commands["funnel"].add_argument("--latency-samples", type=int, default=100)
    commands["budget-study"].add_argument("--cache", type=Path, default=Path(".cache"))
    commands["select-round"].add_argument("--first", type=Path, required=True)
    commands["select-round"].add_argument("--retrained", type=Path)
    commands["predict"].add_argument("--sender", choices=("unknown", "saved", "blocked"), required=True)
    commands["predict"].add_argument("--text", required=True)
    commands["predict"].add_argument("--domain", choices=("sms", "comments"), default="sms")
    commands["serve"].add_argument("--graph-width", type=int, help="Capture short BF16 requests as a CUDA graph")
    commands["serve"].add_argument("--graph-solve", action="store_true", help="Use triangular solve in the graph")
    commands["serve"].add_argument("--port", type=int, default=8765)
    return p


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    cfg = config(args.config)
    action = args.action
    if action == "prepare":
        from .data import prepare
        prepare(args.cache, args.out, cfg)
    elif action in ("vote", "govern"):
        from .labels import govern, vote
        (vote if action == "vote" else govern)(args, cfg)
    elif action in ("preflight", "train", "mine"):
        from .train import mine, preflight, train
        if action in ("preflight", "train"):
            if int(os.environ.get("WORLD_SIZE", "1")) != 1:
                cli.error("Use a single training process per artifact")
            if args.revision and not args.student:
                cli.error("--revision requires --student")
            if args.student:
                cfg["student"] = dict(model=args.student, revision=args.revision or "main")
            if action == "train":
                if args.training_seed is not None:
                    if not 0 <= args.training_seed < 2**32:
                        cli.error("--training-seed must be in [0, 2^32)")
                    cfg["seed"] = args.training_seed
                if args.public_labels and (args.label_source == "governed" or args.soft_supervision):
                    cli.error("Governed hard labels and teacher supervision require --governance")
                if args.soft_supervision is True and cfg["distill_weight"] == 0:
                    cli.error("Enabled soft supervision requires a positive distill_weight")
                if args.soft_supervision is False:
                    cfg["distill_weight"] = 0.
                if args.governance and args.label_source == "original":
                    cfg["label_source"] = "original"
            (preflight if action == "preflight" else train)(args, cfg)
        else:
            mine(args, cfg)
    elif action == "select-round":
        from .validation import select_round
        select_round(args)
    elif action in ("validate", "budget-study"):
        from .validation import budget_study, validate
        (validate if action == "validate" else budget_study)(args, cfg)
    elif action == "compare-funnels":
        from .evaluate import compare_funnels
        compare_funnels(args)
    elif action in ("evaluate", "compare", "funnel"):
        from .evaluate import compare, eval_report, funnel
        if action == "funnel" and (args.latency_samples < 1 or (args.cny_per_hour is not None and
                                   not 0 <= args.cny_per_hour < math.inf)):
            cli.error("Use positive latency samples and a nonnegative finite price")
        {"evaluate": eval_report, "compare": compare, "funnel": funnel}[action](args, cfg)
    else:
        from .model import Runtime
        runtime = Runtime(args.model, args.precision)
        if action == "predict":
            print(json.dumps(runtime.decide(vars(args)), ensure_ascii=False, allow_nan=False))
        else:
            from ..decision.http_service import server
            if args.graph_solve and not args.graph_width:
                cli.error("--graph-solve requires --graph-width")
            if args.graph_width is not None:
                runtime.enable_graph(dict(text="hello", sender="unknown"), args.graph_width, args.graph_solve)
            with server(runtime, args.port) as httpd:
                print(f"Listening at http://127.0.0.1:{httpd.server_port}/decide", flush=True)
                httpd.serve_forever()


if __name__ == "__main__":
    main()
