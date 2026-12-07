import json
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from ..assets import corpus_asset, model_assets
from ..corpus import load_corpus
from ..io import read_json, write_json


def register(commands):
    group = commands.add_parser("decision", help="Structured governance, two-question LoRA training and CPU deployment")
    group.add_argument("--settings", type=Path, default=Path(__file__).resolve().parents[2]/"decision.json")
    subs = group.add_subparsers(dest="action", required=True)
    revision = subs.add_parser("revise", help="Diagnose the reference run and retrain the constrained risk model")
    revision.add_argument("--run", type=Path, required=True, help="Original full decision run")
    revision.add_argument("--out", type=Path, required=True)
    for name in ("govern", "run"):
        cmd = subs.add_parser(name)
        cmd.add_argument("--out", type=Path)
        cmd.add_argument("--incoming", type=Path, help="New field cases with text, sender, risk, reason")
        cmd.add_argument("--adjudications", type=Path, help="Completed training/feedback arbitration CSV")
        cmd.add_argument("--evaluation-adjudications", type=Path, help="Separate validation/test arbitration CSV")
    for name in ("predict", "serve", "loadtest", "compare", "verify", "export"):
        cmd = subs.add_parser(name)
        cmd.add_argument("--run", type=Path, required=True)
        if name == "verify":
            cmd.add_argument("--reference", type=Path, help="Original decision run if a revision run was relocated")
        if name in ("predict", "serve", "loadtest"):
            cmd.add_argument("--precision", choices=("fp32","int8"), default="fp32")
            cmd.add_argument("--artifact", type=Path, help="Alternative exported model directory")
        if name == "export":
            cmd.add_argument("--variant", required=True)
            cmd.add_argument("--out", type=Path, required=True)
        if name == "predict":
            cmd.add_argument("--text", required=True)
            cmd.add_argument("--sender", choices=("unknown","saved","blocked"), required=True)
        if name == "serve":
            cmd.add_argument("--port", type=int, default=8765)
        if name == "loadtest":
            cmd.add_argument("--requests", type=int, default=150)
            cmd.add_argument("--clients", type=int, default=1)
            cmd.add_argument("--replicas", type=int, default=1)
            cmd.add_argument("--matrix", action="store_true", help="Compare both formats at 1/1, 4/1 and 4/2 clients/replicas")
            cmd.add_argument("--out", type=Path, help="New .json timing file and accompanying .md table")
        if name == "compare":
            cmd.add_argument("--set", choices=("test","external"), default="test")
            cmd.add_argument("--predictions", type=Path, required=True)
            cmd.add_argument("--errors", type=Path, help="Write incorrect canonical answers, sorted by confidence")


def handle(args):
    from .deployment import Runtime, loadtest, server
    from .evaluation import comparison, export_errors, read_jsonl
    if args.action == "revise":
        from .revision import run_revision
        run_revision(args.run, args.cache, args.out)
        print(args.out)
        return
    if args.action == "export":
        from ..expert import cpu_setup
        from .data import State
        from .deployment import export
        from .model import Codec, DecisionModel
        frozen = read_json(args.run/"frozen.json")
        if args.variant not in frozen.get("adapters",{}) or args.out.exists():
            raise ValueError("Choose an available trained adapter and a new output directory")
        cfg, spec = frozen["config"], frozen["adapters"][args.variant]
        cpu_setup(cfg["cpu_threads"])
        checkpoint = model_assets(args.cache, mini=spec["depth"] == 4)
        codec = Codec(checkpoint/"vocab.txt", cfg["text_tokens"])
        path = args.run/"adapters"/f"{args.variant}.safetensors"
        if hashlib.sha256(path.read_bytes()).hexdigest() != spec["sha256"]:
            raise ValueError("Adapter fingerprint mismatch")
        net = DecisionModel(checkpoint, codec, spec["depth"], spec["rank"]).load_adapter(path)
        probes = [State(**r) for r in read_jsonl(args.run/"validation-probes.jsonl")]
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.out.parent) as temp:
            staging = Path(temp)/"export"
            export(net, codec, checkpoint, cfg, frozen["temperatures"][args.variant], probes, staging)
            staging.rename(args.out)
        print(args.out)
        return
    if args.action == "verify":
        if (args.run/"revision.json").is_file():
            from .revision_verify import verify_revision
            print(verify_revision(args.run, args.cache, args.reference))
            return
        from .verify import verify
        print(verify(args.run))
        return
    if args.action == "compare":
        cases = read_jsonl(args.run/args.set/"cases.jsonl")
        imported = read_jsonl(args.predictions)
        result = comparison(cases, imported)
        if args.errors:
            if args.errors.exists():
                raise ValueError(f"Choose a new case review path: {args.errors}")
            settings = "revision.json" if (args.run/"revision.json").exists() else "frozen.json"
            cfg = read_json(args.run/settings)["config"]
            args.errors.parent.mkdir(parents=True, exist_ok=True)
            export_errors(cases, imported, cfg["high_confidence"], args.errors)
        print(json.dumps(result, indent=2))
        return
    if args.action == "loadtest":
        if args.out and (args.out.suffix != ".json" or args.out.exists() or args.out.with_suffix(".md").exists()):
            raise ValueError(f"Choose a new .json benchmark output path: {args.out}")
        cases = read_jsonl(args.run/"test"/"cases.jsonl")
        scenarios = [(args.precision, args.clients, args.replicas)]
        if args.matrix:
            scenarios = [(precision, clients, replicas) for clients, replicas in ((1,1),(4,1),(4,2))
                         for precision in ("fp32","int8")]
        artifact = args.artifact or args.run/"export"
        results = [loadtest(artifact, cases, args.requests, clients, precision, replicas)
                   for precision,clients,replicas in scenarios]
        if args.out:
            from .report import http_report
            args.out.parent.mkdir(parents=True, exist_ok=True)
            write_json(args.out, dict(export=read_json(artifact/"manifest.json"), scenarios=results))
            http_report(results, args.out.with_suffix(".md"))
        print(json.dumps([{k:v for k,v in s.items() if k!="elapsed_ms"} for s in results], indent=2))
        return
    if args.action in ("predict","serve"):
        runtime = Runtime(args.artifact or args.run/"export", args.precision)
        if args.action == "predict":
            print(json.dumps(runtime.decide(dict(text=args.text, sender=args.sender))))
        else:
            with server(runtime, args.port) as httpd:
                print(f"Serving 127.0.0.1:{httpd.server_port}/decide", flush=True)
                httpd.serve_forever()
        return
    from .experiment import prepare, run
    cfg = read_json(args.settings)
    if (cfg["delivery_depth"] not in cfg["depths"] or not cfg["depths"] or not set(cfg["depths"]) <= {1,2,4}
            or len(set(cfg["depths"])) != len(cfg["depths"]) or not 2 <= cfg["folds"] <= 10
            or any(type(cfg[k]) is not int or cfg[k] <= 0 for k in
                   ("epochs","batch","lora_rank","cpu_threads","text_tokens","latency_requests","feedback_limit"))
            or not 0.5 <= cfg["confidence"] <= cfg["high_confidence"] <= 1
            or not 0 < cfg["lr"] <= 1 or cfg["text_tokens"] > 384):
        raise ValueError("Invalid decision experiment settings")
    out = args.out or Path("runs")/datetime.now(timezone.utc).strftime("decision-%Y%m%dT%H%M%S%fZ")
    if out.exists():
        raise ValueError(f"Choose a new output path: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    sms, _ = load_corpus(corpus_asset(args.cache))
    with TemporaryDirectory(dir=out.parent, prefix=".decision-") as tmp:
        staging = Path(tmp)
        parts, ledger, sources = prepare(sms, args.cache, cfg, staging, args.incoming,
                                         args.adjudications, args.evaluation_adjudications)
        if args.action == "run":
            tiny = model_assets(args.cache)
            checkpoints = {d: model_assets(args.cache, mini=True) if d == 4 else tiny for d in cfg["depths"]}
            run(parts, ledger, sources, checkpoints, cfg, staging)
        staging.rename(out)
    print(out)
