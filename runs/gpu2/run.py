"""Run the public-label controls and independent reviewer on physical GPU 2."""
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


def invoke(args):
    import torch
    from risk_funnel.llm.__main__ import main
    start = time.monotonic()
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


def queue(adapt_comments=False):
    fails = []

    def stage(name, marker, command, *args):
        output = RUN / name
        if (output / marker).is_file():
            log("already completed", name)
            return True
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "stage",
               command, "--data", str(DATA), "--out", str(output), *map(str, args)]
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

    if not (RUN / "preflight-9b/preflight.json").is_file():
        raise RuntimeError("Expected the verified 9B preflight")
    if adapt_comments:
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
    if sys.argv[1:2] == ["stage"]:
        invoke(sys.argv[2:])
    else:
        lock = os.open(RUN, os.O_RDONLY)
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sys.exit(queue(adapt_comments=sys.argv[1:] == ["adapt-comments"]))
