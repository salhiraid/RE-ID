"""Stand-in for `python -m distill.train` and `python -m problem_extractor.full_eval` in the sweep tests (no torch, starts in milliseconds).

Control directory = env FAKE_CTL: `<id>.mode` (ok | fail_once | oom_once | fail | enospc | segv | sleep; the preflight run of a is `_preflight__a.mode`), `<id>.map` (the
reported mAP, default 0.5), `<id>.spb` (sec_per_batch, default 0.1), `<id>.peak` (peak_mem_mib, default none), `images` (train images, default 640), `delay`
(seconds per epoch), `full_eval_<id>.mode` (ok | fail). Every call is appended to FAKE_CTL/calls.jsonl. A finished fake run has the files of a real one
(log.jsonl, last.pth, best.pth, metrics.json) so the sweep and distill.compare can read them.
"""
import json
import os
import sys
import time
from pathlib import Path


def read(path: Path, default: str) -> str:
    return path.read_text().strip() if path.is_file() else default


def record(ctl: Path, **kw) -> None:
    with open(ctl / "calls.jsonl", "a") as f:
        f.write(json.dumps({"pid": os.getpid(), "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "t": time.time(), **kw}) + "\n")


def full_eval(a, ctl: Path) -> int:
    model, work = a[a.index("--model-name") + 1], Path(a[a.index("--work") + 1])
    record(ctl, kind="full_eval", id=model, argv=a, weights=os.environ.get("REID_WEIGHTS"), device=os.environ.get("REID_DEVICE"),
           pythonpath=os.environ.get("PYTHONPATH"))
    if read(ctl / f"full_eval_{model}.mode", "ok") == "fail":
        print("RuntimeError: full_eval exploded")
        return 3
    work.mkdir(parents=True, exist_ok=True)
    (work / f"{model}.done").write_text("ok")
    return 0


def train(a, ctl: Path) -> int:
    sets = {x.split("=", 1)[0]: x.split("=", 1)[1] for i, x in enumerate(a) if a[i - 1] == "--set"}
    id_, epochs, resume = sets["id"], int(sets["train.epochs"]), "--resume" in a
    out = Path(sets["output.dir"]) / id_
    mode = read(ctl / f"{id_}.mode", "ok")
    n = int(read(ctl / f"{id_}.count", "0"))
    (ctl / f"{id_}.count").write_text(str(n + 1))
    record(ctl, kind="train", id=id_, n=n, resume=resume, argv=a, device=a[a.index("--device") + 1], event="start")
    out.mkdir(parents=True, exist_ok=True)
    log = out / "log.jsonl"
    if not resume:
        for name in ("log.jsonl", "last.pth", "best.pth", "metrics.json"):
            (out / name).unlink(missing_ok=True)
    done = len(log.read_text().splitlines()) if log.is_file() else 0
    if mode == "oom_once" and n == 0 or mode in ("fail", "enospc"):
        print("torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB" if mode == "oom_once" else "RuntimeError: boom" if mode == "fail"
              else "OSError: [Errno 28] No space left on device")
        return 1
    real = id_.removeprefix("_preflight__")
    mAP = float(read(ctl / f"{real}.map", "0.5"))
    delay = float(read(ctl / "delay", "0"))
    last = 1 if mode == "fail_once" and n == 0 else 2 if mode == "sleep" else epochs  # epochs written before the crash / the long sleep
    for e in range(done + 1, max(last, done) + 1):
        time.sleep(delay)
        with open(log, "a") as f:
            f.write(json.dumps({"epoch": e, "eval": {"mAP": mAP * e / epochs, "rank1": mAP * e / epochs + 0.1}}) + "\n")
        (out / "last.pth").write_text("x")
    if mode == "sleep":
        time.sleep(120)
    if last < epochs:
        print("RuntimeError: crashed")
        return 1
    (out / "best.pth").write_text("x")
    (out / "metrics.json").write_text(json.dumps({
        "id": id_, "student": {"backbone": sets.get("student.backbone", "fake")}, "input_size": [256, 128], "embed_dim": 128, "params": {"total": 1e6, "deploy": 5e5},
        "epochs_done": epochs, "epochs": epochs, "finished": True, "best": {"mAP": mAP, "rank1": mAP + 0.1, "rank5": mAP + 0.2, "rank10": mAP + 0.3, "epoch": epochs},
        "train_images": int(read(ctl / "images", "640")), "batches_per_epoch": int(sets.get("train.batches_per_epoch", 10)),
        "sec_per_batch": float(read(ctl / f"{real}.spb", "0.1")), "eval_seconds_per_image": 0.001,
        **({"peak_mem_mib": float(read(ctl / f"{real}.peak", ""))} if (ctl / f"{real}.peak").is_file() else {})}))
    return 139 if mode == "segv" else 0  # segv: the process dies in its teardown AFTER metrics.json was written


if __name__ == "__main__":
    ctl = Path(os.environ["FAKE_CTL"])
    argv = sys.argv[1:]
    sys.exit(full_eval(argv, ctl) if "--encoder" in argv else train(argv, ctl))
