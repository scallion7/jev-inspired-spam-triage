"""Run public-label controls and the governed teacher study on physical GPU 2."""
from datetime import datetime
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
DATA = RUN / "data"
UUID = "GPU-3e47ca47-4da9-3c19-9459-f699b6f9fa7e"
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=UUID,
                  HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1",
                  OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4",
                  TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")


def log(*parts):
    print(datetime.now().astimezone().isoformat(timespec="seconds"), *parts, flush=True)


def verify_host_student():
    import gc
    import numpy as np
    import torch
    from risk_funnel.decision.evaluation import probabilities
    from risk_funnel.io import read_json, write_json
    from risk_funnel.llm.data import Dataset, output_directory
    from risk_funnel.llm.evaluate import canonical
    from risk_funnel.llm.model import Runtime, cuda_device
    from risk_funnel.llm.train import gradient_probe

    device = cuda_device()
    assert torch.cuda.device_count() == 1 and str(torch.cuda.get_device_properties(device).uuid) == UUID[4:]
    assert os.environ.get("JEV_OFFLOAD_STUDENT") == "1"
    data, cfg = Dataset(DATA), read_json(ROOT / "llm.json")
    with output_directory(RUN / "preflight-9b-host") as out:
        probe = gradient_probe(data, cfg, device)
        original = read_json(RUN / "preflight-9b/preflight.json")
        for key in ("base", "training_ids", "dataset_id"):
            if probe[key] != original[key]:
                raise ValueError(f"Gradient probe identity mismatch: {key}")
        # The training graph contains BF16 matrix products. Compare gradient norms
        # within BF16 unit roundoff, and require exact stored inference probabilities.
        tolerance = torch.finfo(torch.bfloat16).eps / 2
        deviations = {}
        for key in ("adapter_grad_norm", "head_grad_norm"):
            deviations[key] = abs(probe[key] / original[key] - 1)
            np.testing.assert_allclose(probe[key], original[key], rtol=tolerance, atol=0.)
        gc.collect()
        torch.cuda.empty_cache()
        baseline = "public-9b-adapted"
        meta, rows, expected = canonical(RUN / (baseline + "-test"), data, "test")
        runtime = Runtime(RUN / baseline)
        batch = rows[:32]
        assert meta["artifact_id"] == runtime.meta["artifact_id"]
        actual = probabilities(runtime.scores(batch, cfg["eval_batch_size"]), runtime.meta["temperatures"]["sms"])
        expected = expected[:len(batch)]
        np.testing.assert_array_equal(actual, expected)
        probe.update(prediction_reference=meta["artifact_id"], prediction_ids=[r["id"] for r in batch],
                     gradient_relative_deviations=deviations, gradient_rtol=tolerance,
                     max_probability_error=float(abs(actual - expected).max()),
                     peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30)
        write_json(out / "preflight.json", probe)
        log("Validated host-backed 9B gradients and public predictions", probe)


def invoke(args):
    from risk_funnel.llm.__main__ import main
    start = time.monotonic()
    if args[0] in ("govern", "compare", "compare-funnels"):
        main(args)
        log("finished", args[0], "elapsed_seconds", round(time.monotonic() - start, 1))
        return
    governed = any(Path(arg).name.startswith("governed-9b-adapted") for arg in args)
    study_model = governed or any(Path(arg).name.startswith("public-9b-adapted") for arg in args)
    if args[0] in ("train", "mine", "evaluate", "funnel", "validate", "budget-study") and study_model:
        precision = args[args.index("--precision") + 1] if "--precision" in args else "bf16"
        gpu_resident = args[0] == "funnel" or precision != "bf16"
        if gpu_resident:
            os.environ.pop("JEV_OFFLOAD_STUDENT", None)
        waiting = False
        while True:
            available = int(subprocess.check_output(
                ["nvidia-smi", "-i", UUID, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                text=True).strip())
            # The public BF16 control reached 15.63 GiB allocated before driver overhead.
            # Both governed fits use the same placement, including when the shared
            # card becomes free between the original fit and the feedback fit.
            if available >= 17 * 1024 and (args[0] != "train" or not governed):
                if waiting:
                    log("GPU 2 ready for 9B", available, "MiB free")
                break
            if available >= 6500 and not gpu_resident:
                os.environ["JEV_OFFLOAD_STUDENT"] = "1"
                log("Using host-backed frozen 9B projections on GPU 2", available, "MiB free")
                if not (RUN / "preflight-9b-host/preflight.json").is_file():
                    subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), "verify-host"],
                                   check=True)
                break
            if not waiting:
                log("Waiting for 9B capacity on GPU 2", available, "MiB free")
                waiting = True
            time.sleep(45)
    import torch
    assert torch.cuda.device_count() == 1
    assert str(torch.cuda.get_device_properties(0).uuid) == UUID.removeprefix("GPU-")
    if args[0] == "train":
        from torch.optim.optimizer import register_optimizer_step_post_hook
        step = 0

        def progress(optimizer, positional, keyword):
            nonlocal step
            step += 1
            if step in (1, 5) or step % 25 == 0:
                torch.cuda.synchronize()
                log("optimizer step", step, "elapsed_seconds", round(time.monotonic() - start, 1),
                    "peak_allocated_GiB", round(torch.cuda.max_memory_allocated() / 2**30, 3))

        register_optimizer_step_post_hook(progress)
    main(args)
    torch.cuda.synchronize()
    log("finished", args[0], "elapsed_seconds", round(time.monotonic() - start, 1),
        "peak_allocated_GiB", round(torch.cuda.max_memory_allocated() / 2**30, 3))


def queue(mode):
    fails = []

    def stage(name, marker, command, *args):
        output = RUN / name
        if (output / marker).is_file():
            log("already completed", name)
            return True
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "stage",
               command, "--out", str(output), *map(str, args)]
        if command != "compare-funnels":
            cmd.extend(["--data", str(DATA)])
        log("starting", name, *cmd[4:])
        rc = subprocess.run(cmd).returncode
        if rc or not (output / marker).is_file():
            fails.append(name)
            log("failed", name, "exit", rc)
            return False
        return True

    def fit(size, revision=None):
        args = ["--public-labels"]
        if revision:
            args.extend(["--student", f"Qwen/Qwen3.5-{size.upper()}", "--revision", revision])
        return stage("public-" + size, "model.json", "train", *args)

    def evaluate(size, splits):
        for split in splits:
            stage(f"public-{size}-{split}", "report.json", "evaluate", "--model", RUN / ("public-" + size),
                  "--split", split)

    def selected_feedback_model():
        from argparse import Namespace
        from risk_funnel.io import read_json
        from risk_funnel.llm.validation import select_round
        first = RUN / "governed-9b-adapted"
        feedback = read_json(RUN / (first.name + "-feedback") / "selection.json")
        retrained = RUN / (first.name + "-retrained") if feedback["selected"] else None
        for model in (first, retrained):
            if model and not stage(model.name + "-validation", "validation.json", "validate", "--model", model):
                raise RuntimeError(f"Missing development metrics for {model}")
        chosen = select_round(Namespace(data=DATA, first=first, retrained=retrained, out=RUN / "round-selection"))
        log("Validation selected", chosen)
        return chosen

    if not (RUN / "preflight-9b/preflight.json").is_file():
        raise RuntimeError("Expected the verified 9B preflight")
    if mode == "quantization-study":
        model = selected_feedback_model()
        if not stage(model + "-funnel", "funnel.json", "funnel", "--model", RUN / model):
            return 1
        output = model + "-int4"
        quant = ["--model", RUN / model, "--precision", "int4"]
        if not stage(output + "-funnel", "funnel.json", "funnel", *quant):
            return 1
        if not stage(output + "-delta-funnel", "comparison.json", "compare-funnels",
                     "--left", RUN / (model + "-funnel"), "--right", RUN / (output + "-funnel")):
            return 1
        for split in ("test", "video_holdout"):
            scored = f"{output}-{split}"
            if not stage(scored, "report.json", "evaluate", *quant, "--split", split):
                return 1
            if not stage(f"{output}-delta-{split}", "comparison.json", "compare", "--split", split,
                         "--left", RUN / f"{model}-{split}", "--right", RUN / scored):
                return 1
        return 0
    if mode == "ablation-study":
        from scripts.governance_study import run_study
        return run_study(stage, RUN)
    if mode == "teacher-study":
        if not stage("teacher", "manifest.json", "vote", "--role", "teacher", "--shard",
                     "--gpu-memory-gib", "21", "--resume", "--layer-group-rows", "32"):
            return 1
        for name, flags in (("labels-mean", []), ("labels-strict", ["--require-order-agreement"])):
            if not stage(name, "manifest.json", "govern", "--teacher", RUN / "teacher",
                         "--reviewer", RUN / "reviewer", *flags):
                return 1
        governance = ["--governance", RUN / "labels-strict"]
        first = "governed-9b-adapted"
        second = first + "-retrained"
        selection = first + "-feedback"
        baseline = "public-9b-adapted"
        for model in (first, second):
            extra = ["--feedback", RUN / selection] if model == second else []
            if not stage(model, "model.json", "train", *governance, "--adapt-comments", *extra):
                return 1
            for split in ("test", "video_holdout"):
                scored = f"{model}-{split}"
                if not stage(scored, "report.json", "evaluate", "--model", RUN / model, "--split", split):
                    return 1
                reference = baseline if model == first else first
                if not stage(f"{model}-delta-{split}", "comparison.json", "compare", "--split", split,
                             "--left", RUN / f"{reference}-{split}", "--right", RUN / scored):
                    return 1
            if model == first:
                from risk_funnel.io import read_json
                if not stage(selection, "selection.json", "mine", "--model", RUN / first, *governance):
                    return 1
                if not read_json(RUN / selection / "selection.json")["selected"]:
                    log("No admitted feedback errors to retrain on")
                    break
        model = selected_feedback_model()
        if not stage(model + "-funnel", "funnel.json", "funnel", "--model", RUN / model):
            return 1
        log("teacher study finished")
        return 0
    if mode == "adapt-comments":
        model = "public-9b-adapted"
        if not stage(model, "model.json", "train", "--public-labels", "--adapt-comments"):
            return 1
        for split in ("video_holdout", "test"):
            output = f"{model}-{split}"
            if stage(output, "report.json", "evaluate", "--model", RUN / model, "--split", split):
                stage(f"{model}-delta-{split}", "comparison.json", "compare", "--split", split,
                      "--left", RUN / f"public-9b-{split}", "--right", RUN / output)
        log("9B adaptation finished", "failed stages", fails)
        return 1 if fails else 0
    nine = fit("9b")
    stage("reviewer", "manifest.json", "vote", "--role", "reviewer")
    if nine:
        evaluate("9b", ("test", "video_holdout", "external"))
        stage("public-9b-funnel", "funnel.json", "funnel", "--model", RUN / "public-9b")
    for size, revision in (("4b", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"),
                           ("2b", "15852e8c16360a2fea060d615a32b45270f8a8fc")):
        if fit(size, revision):
            evaluate(size, ("test", "video_holdout"))
            for split in ("test", "video_holdout"):
                left, right = RUN / f"public-{size}-{split}", RUN / f"public-9b-{split}"
                if (left / "report.json").is_file() and (right / "report.json").is_file():
                    stage(f"public-{size}-vs-9b-{split}", "comparison.json", "compare",
                          "--split", split, "--left", left, "--right", right)
    log("queue finished", "failed stages", fails)
    return 1 if fails else 0


if __name__ == "__main__":
    if sys.argv[1:] == ["verify-host"]:
        verify_host_student()
    elif sys.argv[1:2] == ["stage"]:
        invoke(sys.argv[2:])
    else:
        lock = os.open(RUN, os.O_RDONLY)
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        mode = sys.argv[1:] or ["public"]
        if len(mode) != 1 or mode[0] not in ("public", "adapt-comments", "teacher-study", "ablation-study", "quantization-study"):
            sys.exit("Expected public, adapt-comments, teacher-study, ablation-study, quantization-study, or stage")
        sys.exit(queue(mode[0]))
