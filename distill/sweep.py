"""Unattended sweep: train a list of distillation configs on a GPU pool, then compare and evaluate the best ones on the problem pipeline.

    python -m distill.sweep --sweep configs/distill/sweep.yaml [--gpus 2 3] [--max-hours H] [--epochs 60] [--stages A B C D] [--only ID ...]
                            [--dry-run] [--label-map experiments/label_map.json] [--min-free-mib 12000]
                            [--top N --full-eval-config <yaml> --work <dir>] [--set KEY=VALUE ...] [--device cuda]
    # server wrapper (env defaults, venv): scripts/run_sweep.sh <same args>;  docs/DISTILLATION.md "Unattended sweep"

sweep.yaml: `runs:` = a list of {id, stage, base (configs/distill/<base>.yaml or a path), set: {dotted.key: value}, init: scratch (optional)}.
Each run is `python -m distill.train --config <base> --set id=<id> --set data.label_map=<map> --set train.epochs=N ... --set <run overrides>
--device cuda` with CUDA_VISIBLE_DEVICES=<gpu>. Stages are queued in order (A first), so when time runs out the most important runs are done.
ImageNet weights are offline: models/pretrained/<backbone>.pth or models/<backbone>_imagenet.pth is passed as student.pretrained_path. A run whose backbone
has no such file is SKIPPED (listed loudly with the torchreid download URL); --allow-scratch trains it from random weights instead (init "scratch (no weights
file)"); `init: scratch` runs always start from random weights. Nothing is ever downloaded.

Per run: finished (metrics.json, also when the process exited non-zero after writing it) -> done, never relaunched or overwritten; lock
experiments/sweep/<id>/.running (pid + host + cmdline) or a `distill.train` process of that id -> "running elsewhere: skipped"; last.pth without metrics.json ->
`--resume`; one retry (resume) after a failure; an OOM in the log requeues the run once at the END of the queue; 3 failures with the same non-OOM error within
10 minutes pause the sweep for 30 minutes (then one more try). A GPU must have --min-free-mib free (auto: 1.3 x the largest preflight peak + 1024, at least
4096, 12000 before the preflight) BEFORE a run is taken from the queue; when all GPUs stay busy for --gpu-wait-hours the sweep exits with code 3.
--max-hours stops LAUNCHING new runs. One sweep per experiments folder (experiments/sweep/sweep.lock).
SIGINT / SIGTERM: stop launching, terminate the children (checkpoints are per epoch, resumable), remove the own locks, exit 130.
experiments/sweep/sweep_status.md is rewritten after every change; logs in logs/sweep/<id>.log. Afterwards experiments/sweep/compare.md, and with --top N the N
best runs (VeRi mAP) go through problem_extractor.full_eval (GPU picked and waited for like above). Re-running the same command resumes everything.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from . import compare, compare_osnet, preflight, train

ROOT = Path(__file__).resolve().parents[1]
OOM = re.compile(r"out of memory|OutOfMemoryError", re.I)
RUN_KEYS = {"id", "stage", "base", "set", "init", "axis", "value", "baseline", "config_id", "fixed"}
TERM_GRACE = 30  # seconds between SIGTERM and SIGKILL of a child
PF = "_preflight__"


def say(msg: str) -> None:
    print(f"[sweep {dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


def die(msg: str):
    raise SystemExit(f"sweep error: {msg}")


@dataclass
class Job:
    id: str
    stage: str
    base: str = ""
    sets: list = field(default_factory=list)  # every (key, value) passed to distill.train, in order
    over: dict = field(default_factory=dict)  # the run-specific overrides of sweep.yaml (for the tables)
    init: str = ""
    epochs: int = 0
    status: str = "queued"
    note: str = ""
    gpu: int | None = None
    started: float | None = None
    seconds: float = 0.0
    attempt_start: float | None = None
    retried: bool = False
    oom_requeued: bool = False
    meta: dict = field(default_factory=dict)  # -> experiments/<id>/sweep_meta.json (stage, axis, value, baseline, config_id, seed, init)
    p: int = 16  # the real run's P x K and batches_per_epoch (null = images // (p * k)) and eval period, for the time estimate
    k: int = 4
    bpe_cfg: int | None = None
    eval_every: int = 5
    backbone: str = ""
    skip: str = ""  # why the run is not started at all (no weights file); shown as the status
    pf: dict | None = None  # preflight result: ok (True / False / None = not checked), why, sec_per_batch, peak_mem_mib, train_images, eval_seconds_per_image, done
    est: dict | None = None  # estimated seconds of the real run (distill.preflight.estimate)
    sched: tuple | None = None  # simulated (start, end) seconds
    model: str = ""  # stage E: the student id that is evaluated
    cmd: list = field(default_factory=list)  # stage E: the full command
    env: dict = field(default_factory=dict)  # stage E: extra environment


# ---- plan ---------------------------------------------------------------------------------------------------------

def set_arg(key: str, value) -> str:
    """`key=value` for --set (strings stay bare when YAML reads them back as the same string)."""
    try:
        bare = isinstance(value, str) and train._yaml(value) == value
    except yaml.YAMLError:
        bare = False
    return f"{key}={value if bare else json.dumps(value)}"


def find_weights(backbone: str, root=ROOT) -> str | None:
    """models/pretrained/<backbone>.pth, then models/<backbone>_imagenet.pth (absolute path of the first that exists)."""
    for rel in (f"models/pretrained/{backbone}.pth", f"models/{backbone}_imagenet.pth"):
        if (Path(root) / rel).is_file():
            return str((Path(root) / rel).resolve())
    return None


def _abs(p, root=ROOT) -> Path:
    p = Path(p)
    return p if p.is_absolute() else Path(root) / p


def build_plan(sweep, root=ROOT, exp=None, epochs: int = 60, label_map="experiments/label_map.json", stages=None, only=None, cli_sets=(), seed=None,
               max_runs=None, allow_scratch=False) -> list[Job]:
    """sweep.yaml -> [Job] in file (= priority) order. Every config is loaded and validated here, so a bad override stops the sweep before it starts.
    `fixed: [key]` of a run: --epochs / --set do not apply to that key (its `set:` value does; epochs and warmup follow it). seed: every run gets
    `seed=S` and the id suffix `__s<S>` (the runs of the yaml that set a seed themselves are dropped). stages: names or prefixes ("O" = O1..O5).
    A run whose backbone has no weights file (and is not `init: scratch`) gets job.skip unless allow_scratch (then it starts from random weights)."""
    root = Path(root)
    exp = _abs(exp or "experiments", root)
    spec = yaml.safe_load(Path(sweep).read_text(encoding="utf-8")) or {}
    runs = spec.get("runs") if isinstance(spec, dict) else None
    if not isinstance(runs, list) or not runs:
        die(f"{sweep}: needs a non-empty `runs:` list")
    seen = set()
    for r in runs:
        extra = set(r) - RUN_KEYS
        if extra or not {"id", "stage", "base"} <= set(r):
            die(f"{sweep}: run {r.get('id', r)!r}: needs id, stage, base; allowed keys {sorted(RUN_KEYS)}, got extra {sorted(extra)}")
        if r["id"] in seen:
            die(f"{sweep}: duplicate id {r['id']!r}")
        seen.add(r["id"])
        if set(r.get("fixed") or []) - set(r.get("set") or {}):
            die(f"{sweep}: run {r['id']!r}: fixed keys {sorted(set(r['fixed']) - set(r.get('set') or {}))} need a value in set:")
    suffix = f"__s{seed}" if seed is not None else ""
    runs = [r for r in runs if seed is None or "seed" not in (r.get("set") or {})]
    stage_names = list(dict.fromkeys(str(r["stage"]) for r in runs))
    if stages:
        bad = [x for x in stages if not any(n.startswith(x) for n in stage_names)]
        if bad:
            die(f"unknown stage(s) {bad}; the sweep has {stage_names} (a prefix like O selects O1..O5)")
        runs = [r for r in runs if any(str(r["stage"]).startswith(x) for x in stages)]
    if only:
        bad = set(only) - {r["id"] + suffix for r in runs}
        if bad:
            die(f"--only: unknown id(s) {sorted(bad)} (in the selected stages); ids: {[r['id'] + suffix for r in runs]}")
        runs = [r for r in runs if r["id"] + suffix in only]
    runs = runs[:max_runs]
    if not runs:
        die("nothing to run")
    jobs = []
    for r in runs:
        over, fixed = dict(r.get("set") or {}), list(r.get("fixed") or [])
        base = _abs(r["base"] if "/" in r["base"] or r["base"].endswith(".yaml") else f"configs/distill/{r['base']}.yaml", root)
        id_ = r["id"] + suffix
        ep = over.get("train.epochs", epochs)
        sets = [("id", id_), ("data.label_map", str(_abs(label_map, root))), ("output.dir", str(exp)), ("output.log_md", str(exp / "LOG.md")),
                ("train.epochs", ep), ("train.warmup_epochs", min(5, ep // 10)), *([("seed", seed)] if seed is not None else []),
                *[kv for kv in cli_sets if kv[0] not in fixed], *over.items()]
        backbone = over.get("student.backbone") or train._read(base).get("student", {}).get("backbone") or train._read(train.BASE_CONFIG)["student"]["backbone"]
        weights = None if r.get("init") == "scratch" else find_weights(backbone, root)
        if weights:
            init, init_sets = f"imagenet ({Path(weights).relative_to(root) if Path(weights).is_relative_to(root) else weights})", [("student.pretrained_path", weights)]
        else:
            init, init_sets = ("scratch" if r.get("init") == "scratch" else "scratch (no weights file)"), [("student.pretrained", False)]
        sets[6:6] = init_sets  # before the CLI and run overrides, which may still replace them
        skip = ""
        if not weights and r.get("init") != "scratch" and not allow_scratch:
            skip = (f"no weights file (expected models/pretrained/{backbone}.pth or models/{backbone}_imagenet.pth)")
            init = "none (skipped: no weights file)"
        cfg = train.load_config(base, dict(sets))
        t = cfg["train"]
        meta = {"id": id_, "stage": str(r["stage"]), "axis": r.get("axis", "other"), "value": r.get("value", id_), "baseline": bool(r.get("baseline", False)),
                "config_id": r.get("config_id", r["id"]), "seed": cfg["seed"], "init": init if not skip else "scratch (no weights file)"}
        jobs.append(Job(id_, str(r["stage"]), str(base), sets, over, init, t["epochs"], meta=meta, p=t["p"], k=t["k"], bpe_cfg=t["batches_per_epoch"], eval_every=cfg["eval"]["every"], skip=skip, backbone=cfg["student"]["backbone"]))
    return jobs


def write_meta(exp: Path, job: Job) -> None:
    d = exp / job.id
    d.mkdir(parents=True, exist_ok=True)
    (d / "sweep_meta.json").write_text(json.dumps(job.meta, indent=1) + "\n", encoding="utf-8")


# ---- machine state: gpus, locks, other processes --------------------------------------------------------------------

def smi(field_: str) -> list[str] | None:
    """One line per GPU of `nvidia-smi --query-gpu=<field>`; None when nvidia-smi is not installed, [] when it fails."""
    try:
        p = subprocess.run(["nvidia-smi", f"--query-gpu={field_}", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None if isinstance(exc, FileNotFoundError) else []
    return [ln.strip() for ln in p.stdout.splitlines() if ln.strip()] if p.returncode == 0 else []


def smi_table() -> dict[int, int] | None:
    """{GPU index: free MiB} from nvidia-smi; -1 = memory not readable (counts as NOT free, shown as unknown); None = no nvidia-smi; {} = it failed."""
    lines = smi("index,memory.free")
    if lines is None:
        return None
    out = {}
    for ln in lines:
        idx, _, mem = (x.strip() for x in ln.partition(","))
        if idx.isdigit():
            try:
                out[int(idx)] = int(float(mem))
            except ValueError:
                out[int(idx)] = -1
    return out


def default_gpus() -> list[int]:
    return sorted(smi_table() or [0])


def gpu_free_mib(gpu: int) -> int | None:
    """Free memory of GPU #gpu in MiB; None = no nvidia-smi (the gate is skipped); -1 = unknown or missing GPU (never free enough)."""
    table = smi_table()
    return None if table is None else table.get(gpu, -1)


def validate_gpus(gpus: list[int]) -> None:
    table = smi_table()
    if table is None:
        say("warning: nvidia-smi not found, --gpus cannot be checked and the free-memory gate is off")
    elif not table:
        die("nvidia-smi is installed but reports no GPU (or failed)")
    elif set(gpus) - set(table):
        die(f"--gpus {sorted(set(gpus) - set(table))} not reported by nvidia-smi (it reports {sorted(table)})")


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


RUN_NEEDLES = ("distill.train", "distill.sweep")


def pid_is(pid: int, needles) -> bool:
    """Is pid alive, and (when /proc is readable) is its command line one of ours? A pid that was reused after a reboot is not."""
    if not _pid_alive(pid):
        return False
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return True
    return any(n.encode() in raw for n in needles)


def lock_alive(path: Path, needles=RUN_NEEDLES) -> bool:
    try:
        info = json.loads(path.read_text(encoding="utf-8"))
        pid, host = int(info["pid"]), info["host"]
    except (OSError, ValueError, KeyError, TypeError):
        return False  # unreadable = stale
    return host != socket.gethostname() or pid_is(pid, needles)  # another host: cannot tell, trust the lock (delete the file if it is stale)


def try_lock(path: Path, needles=RUN_NEEDLES) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            if lock_alive(path, needles):
                return False
            path.unlink(missing_ok=True)
            continue
        with os.fdopen(fd, "w") as f:
            json.dump({"pid": os.getpid(), "host": socket.gethostname(), "started": dt.datetime.now().isoformat(timespec="seconds")}, f)
        return True
    return False


def unlock(path: Path) -> None:
    try:
        if json.loads(path.read_text(encoding="utf-8")).get("pid") == os.getpid():
            path.unlink()
    except (OSError, ValueError):
        pass
    try:
        path.parent.rmdir()  # only when empty: a skipped run leaves no folder behind
    except OSError:
        pass


def ps_lines() -> list[str]:
    try:
        return subprocess.run(["ps", "-eo", "args="], capture_output=True, text=True, timeout=30).stdout.splitlines()
    except (OSError, subprocess.TimeoutExpired):
        return []


def runs_id(line: str, id_: str, exp: Path) -> bool:
    """Is this command line a `distill.train` run of experiment id_ that writes into the folder exp? (`--set id=<id>`, else the stem of `--config`; the
    folder is `--set output.dir=`, else the default `experiments` of the repo: a manual run of the same id in another folder is not ours.)"""
    if "distill.train" not in line:
        return False
    m = re.search(r"--set\s+id=(\S+)", line)
    if m:
        if m.group(1).strip("\"'") != id_:
            return False
    else:
        m = re.search(r"--config\s+(\S+)", line)
        if not (m and Path(m.group(1)).stem == id_):
            return False
    m = re.search(r"--set\s+output\.dir=(\S+)", line)
    folder = Path(m.group(1).strip("\"'")) if m else Path("experiments")
    folder = folder if folder.is_absolute() else ROOT / folder
    return folder.resolve() == Path(exp).resolve()


def run_state(exp: Path, id_: str) -> str:
    d = exp / id_
    return "done" if (d / "metrics.json").is_file() else "resume" if (d / "last.pth").is_file() else "fresh"


def progress(d: Path) -> tuple[int, dict | None]:
    """(last epoch, best eval dict) from experiments/<id>/log.jsonl."""
    ep, best = 0, None
    try:
        lines = (d / "log.jsonl").read_text(encoding="utf-8").splitlines()
    except OSError:
        return 0, None
    for ln in lines:
        try:
            e = json.loads(ln)
        except ValueError:
            continue
        ep = e.get("epoch", ep)
        ev = e.get("eval")
        if ev and (best is None or ev["mAP"] > best["mAP"]):
            best = ev
    return ep, best


def weights_report(jobs: list[Job]) -> str:
    """The pretrained weight files that are missing (runs skipped, or from random weights with --allow-scratch), with the torchreid download URLs; '' when none."""
    miss: dict[str, list[Job]] = {}
    for j in jobs:
        if "no weights file" in j.init and j.backbone:
            miss.setdefault(j.backbone, []).append(j)
    if not miss:
        return ""
    try:
        from torchreid.reid.models.osnet import pretrained_urls
    except Exception:  # torchreid not installed here
        pretrained_urls = {}
    n_skip = sum(1 for js in miss.values() for j in js if j.skip)
    lines = [f"MISSING PRETRAINED WEIGHT FILES: {sum(len(v) for v in miss.values())} runs "
             + (f"({n_skip} SKIPPED; start with --allow-scratch to train them from random weights instead)" if n_skip else "start from RANDOM weights (--allow-scratch) and are not comparable with the ImageNet runs")]
    for bb, js in miss.items():
        how = (f"download {pretrained_urls[bb]}" if bb in pretrained_urls else
               f"timm / torchvision state dict: on a machine with internet torch.save(timm.create_model('{bb}', pretrained=True).state_dict(), 'models/pretrained/{bb}.pth')")
        lines.append(f"  - {bb}: put the file at models/pretrained/{bb}.pth or models/{bb}_imagenet.pth ({how}); runs: {', '.join(j.id for j in js)}")
    return "\n".join(lines)


def link_shared(exp: Path, shared: Path) -> None:
    """Make the files the comparison tools look for visible in the sweep folder: teacher_reference.json (and label_map.json) of the shared experiments folder."""
    if Path(shared).resolve() == Path(exp).resolve():
        return
    for name in ("teacher_reference.json", "label_map.json"):
        src, dst = Path(shared) / name, Path(exp) / name
        if src.is_file() and not (dst.exists() or dst.is_symlink()):
            try:
                dst.symlink_to(src.resolve())
            except OSError:
                shutil.copy2(src, dst)


# ---- tables ----------------------------------------------------------------------------------------------------------

def _pct(v) -> str:
    return "-" if v is None else f"{v * 100:.1f}"


def _t(ts) -> str:
    return "-" if ts is None else dt.datetime.fromtimestamp(ts).strftime("%m-%d %H:%M")


def plan_table(jobs: list[Job], exp: Path) -> str:
    rows = ["| # | stage | id | base | overrides | epochs | init | existing state |", "|---|---|---|---|---|---|---|---|"]
    lines = ps_lines()
    for i, j in enumerate(jobs, 1):
        st = run_state(exp, j.id)
        if st == "resume":
            st = f"resume (epoch {progress(exp / j.id)[0]}/{j.epochs})"
        if st != "done" and any(runs_id(ln, j.id, exp) for ln in lines):
            st = "running elsewhere"
        if j.skip and st != "done":
            st = "SKIPPED: no weights file"
        over = ", ".join(f"{k}={json.dumps(v)}" for k, v in j.over.items()) or "-"
        rows.append(f"| {i} | {j.stage} | {j.id} | {Path(j.base).stem} | {over} | {j.epochs} | {j.init} | {st} |")
    return "\n".join(rows)


# ---- the sweep -------------------------------------------------------------------------------------------------------

class Sweep:
    def __init__(self, jobs: list[Job], args, gpus: list[int], exp: Path, logs: Path, launch: str):
        self.jobs, self.args, self.gpus, self.exp, self.logs, self.launch_text = jobs, args, gpus, exp, logs, launch
        self.queue = collections.deque(jobs)
        self.active = 0
        self.cv = threading.Condition()
        self.state_lock = threading.Lock()
        self.stop = threading.Event()
        self.stop_at = None
        self.start = time.time()
        self.deadline = self.start + args.max_hours * 3600 if args.max_hours else None
        self.train_prefix = shlex.split(args.train_cmd) if args.train_cmd else [sys.executable, "-m", "distill.train"]
        self.status_path = exp / "sweep_status.md"
        self.pf_head = ""  # the preflight summary (stage ETAs, warnings, failures) shown at the top of the status file
        self.min_free = args.min_free_mib  # MiB a GPU needs before a run starts there; "auto" = 12000 until the preflight has measured the peak memory
        self.min_free_note = "auto: 12000 until the preflight has measured the peak memory" if args.min_free_auto else "--min-free-mib"
        self.gpu_busy: dict[int, tuple[float, int]] = {}  # gpu -> (busy since, free MiB) while its worker waits for memory
        self.gave_up = False
        self.pause_until, self.pause_note, self.fail_log, self.paused_keys = 0.0, "", [], set()  # fail-fast pause of the queue
        self.weights_note = ""
        self.pf_dir = exp / "_preflight" / str(os.getpid())
        self.lock_path = exp / "sweep.lock"

    # status file
    def save(self) -> None:
        now = time.time()
        counts = collections.Counter(j.status.split(":")[0].split(" (")[0] for j in self.jobs)
        head = [
            "# Distillation sweep status", "",
            f"Updated {dt.datetime.fromtimestamp(now):%Y-%m-%d %H:%M:%S}, sweep started {dt.datetime.fromtimestamp(self.start):%Y-%m-%d %H:%M:%S}, "
            f"pid {os.getpid()} on {socket.gethostname()}.", "",
            "Launch command (rerun it as it is to resume after a stop or a reboot):", "", f"    {self.launch_text}", "",
            f"Experiments folder {self.exp}, GPUs {self.gpus}, epochs {self.args.epochs}, min free {self.min_free} MiB ({self.min_free_note}), "
            f"max hours {self.args.max_hours or 'none'}, label map {self.args.label_map}, logs {self.logs}.", "",
            "Summary: " + ", ".join(f"{n} {s}" for s, n in sorted(counts.items())), "",
            *self.alerts(now),
            *(["## Preflight (every run, per-run table in <experiments>/preflight.md)", "", self.pf_head, ""] if self.pf_head else []),
            "## Runs", "",
            "| id | stage | status | gpu | epoch | best mAP | best R1 | init | started | seconds | est h | peak MiB | note |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        rows = []
        for j in self.jobs:
            ep, best = progress(self.exp / (j.model or j.id)) if not j.model else (None, None)
            secs = j.seconds + (now - j.attempt_start if j.attempt_start else 0)
            rows.append(f"| {j.id} | {j.stage} | {j.status} | {'-' if j.gpu is None else j.gpu} | "
                        f"{'-' if ep is None else f'{ep}/{j.epochs}'} | {_pct((best or {}).get('mAP'))} | {_pct((best or {}).get('rank1'))} | "
                        f"{j.init or '-'} | {_t(j.started)} | {int(secs)} | {preflight._h(j.est and j.est['total_s'])} | "
                        f"{'-' if not (j.pf and j.pf.get('peak_mem_mib')) else int(j.pf['peak_mem_mib'])} | {j.note.replace('|', '/').replace(chr(10), ' ')} |")
        with self.state_lock:
            tmp = self.status_path.with_name(self.status_path.name + ".tmp")
            tmp.write_text("\n".join(head + rows) + "\n", encoding="utf-8")
            os.replace(tmp, self.status_path)

    def alerts(self, now: float) -> list[str]:
        """Lines for the top of the status file: busy GPUs, a paused queue, missing weight files."""
        out = []
        busy = dict(self.gpu_busy)
        if busy:
            out += [f"- gpu {g} busy ({'free memory unknown' if free < 0 else f'free {free} MiB'}, needs {self.min_free} MiB) since {_t(since)}" for g, (since, free) in sorted(busy.items())]
            if len(busy) == len(self.gpus):
                out.append(f"- **all GPUs busy since {_t(min(v[0] for v in busy.values()))}**: the sweep keeps waiting"
                           + (f" (gives up after --gpu-wait-hours {self.args.gpu_wait_hours:g})" if self.args.gpu_wait_hours else ""))
        if now < self.pause_until:
            out.append(f"- **{self.pause_note}**")
        if self.weights_note:
            out += ["", self.weights_note]
        return out + [""] if out else []

    def set(self, job: Job, status: str, note: str | None = None) -> None:
        job.status = status
        if note is not None:
            job.note = note
        say(f"{job.id}: {status}" + (f" ({job.note})" if job.note else ""))
        self.save()

    # queue
    def take(self) -> Job | None:
        with self.cv:
            if not self.queue:
                return None
            self.active += 1
            return self.queue.popleft()

    def finish(self, job: Job, requeue: bool) -> None:
        with self.cv:
            if requeue:
                self.queue.append(job)  # at the END: the other runs go first
            self.active -= 1
            self.cv.notify_all()

    def late(self) -> bool:
        return self.deadline is not None and time.time() > self.deadline

    def gate(self, gpu: int) -> str:
        """Wait until GPU `gpu` has min_free MiB free (and the queue is not paused) BEFORE a run is taken from the queue: a run is never discarded because
        a GPU is busy, the other GPUs keep draining the queue. -> ok | stop | late | gaveup | empty (somebody else took the last run)."""
        while True:
            if self.stop.is_set():
                return "stop"
            if self.gave_up:
                return "gaveup"
            if self.late():
                return "late"
            with self.cv:
                if not self.queue:
                    return "empty"
            now = time.time()
            if now < self.pause_until:
                self.stop.wait(min(self.args.poll_seconds, self.pause_until - now))
                continue
            free = gpu_free_mib(gpu)
            if free is None or free >= self.min_free:
                if self.gpu_busy.pop(gpu, None):
                    say(f"gpu {gpu} is free again")
                    self.save()
                return "ok"
            since = self.gpu_busy.get(gpu, (now, free))[0]
            if gpu not in self.gpu_busy:
                say(f"gpu {gpu} busy ({'free memory unknown' if free < 0 else f'{free} MiB free'}, needs {self.min_free}): waiting")
            self.gpu_busy[gpu] = (since, free)
            self.save()
            h = self.args.gpu_wait_hours
            if h and len(self.gpu_busy) == len(self.gpus) and now - min(v[0] for v in self.gpu_busy.values()) > h * 3600:
                self.gave_up = True
                say(f"all GPUs have been busy for more than {h:g} h (--gpu-wait-hours): giving up, nothing is lost, rerun the same command later")
            self.stop.wait(self.args.poll_seconds)

    def worker(self, gpu: int) -> None:
        while not self.stop.is_set():
            with self.cv:
                if not self.queue:
                    if self.active == 0:
                        return
                    self.cv.wait(1)  # a running run may still be requeued (OOM)
                    continue
            if self.gate(gpu) != "ok":
                if self.stop.is_set() or self.gave_up or self.late():
                    return
                continue
            job = self.take()
            if job is None:
                continue
            requeue = False
            try:
                requeue = self.run_job(job, gpu)
            except Exception as exc:  # a bug must not kill the pool
                self.set(job, "failed", f"sweep error: {type(exc).__name__}: {exc}")
            finally:
                self.finish(job, requeue)

    def register_failure(self, job: Job, last: str) -> bool:
        """Fail fast: 3 final failures in a row with the same non-OOM error within --pause-window seconds (disk full, lost mount) pause the whole queue for
        --pause-seconds; the 3 runs are retried once after it. Returns True when `job` itself is to be requeued."""
        now, key = time.time(), re.sub(r"\d+", "#", last)[:80]
        with self.cv:
            self.fail_log.append((now, key, job))
            recent = self.fail_log[-3:]
            if len(recent) < 3 or len({k for _, k, _ in recent}) != 1 or recent[-1][0] - recent[0][0] > self.args.pause_window or key in self.paused_keys:
                return False
            self.paused_keys.add(key)
            self.pause_until = now + self.args.pause_seconds
            self.pause_note = (f"PAUSED until {_t(self.pause_until)}: 3 consecutive runs failed with the same error ({last[:100]}); the queue waits "
                               f"{self.args.pause_seconds / 60:g} min (disk full? lost mount?) and those runs are retried once")
            say(self.pause_note)
            for _, _, j in recent[:-1]:
                j.status, j.note = "queued", "requeued after the pause (same error as its two predecessors)"
                self.queue.append(j)
            self.fail_log.clear()
            return True

    # one run
    def run_job(self, job: Job, gpu: int) -> bool:
        """Returns True when the job must be requeued (OOM once, or after a fail-fast pause)."""
        if run_state(self.exp, job.id) == "done":
            write_meta(self.exp, job)
            self.set(job, "done", "finished before (metrics.json exists)")
            return False
        lock = self.exp / job.id / ".running"
        got = try_lock(lock)
        if got and any(runs_id(ln, job.id, self.exp) for ln in ps_lines()):
            unlock(lock)
            got = False
        if not got:
            self.set(job, "running elsewhere: skipped", "lock file or a distill.train process of this id")
            return False
        try:
            write_meta(self.exp, job)
            if self.stop.is_set():
                self.set(job, "not started (interrupted)", "")
                return False
            while True:
                resume = run_state(self.exp, job.id) == "resume"
                rc, oom, last, _ = self.launch(job, gpu, resume)
                if self.stop.is_set():
                    self.set(job, "interrupted", "terminated by the sweep; resumable")
                    return False
                if (self.exp / job.id / "metrics.json").is_file():  # finished, whatever the exit code says (a crash at interpreter exit must not rerun / overwrite it)
                    best = progress(self.exp / job.id)[1]
                    self.set(job, "done", f"best mAP {_pct((best or {}).get('mAP'))} R1 {_pct((best or {}).get('rank1'))}" + (f"; exit code {rc} AFTER metrics.json was written" if rc else ""))
                    self.fail_log.clear()
                    return False
                why = "oom" if oom else f"exit {rc}"
                if oom and not job.oom_requeued:
                    job.oom_requeued = True
                    self.set(job, "queued", "after OOM: requeued at the end of the queue")
                    return True
                if not oom and not job.retried:
                    job.retried = True
                    self.set(job, "retrying", f"after {why}: {last}")
                    continue
                if not oom and self.register_failure(job, last):
                    self.set(job, "queued", f"after {why}: {last}; the queue is paused, this run is retried once after the pause")
                    return True
                self.set(job, "failed: oom" if oom else "failed", f"{why}: {last}")
                return False
        finally:
            unlock(lock)

    def train_cmd(self, job: Job, resume: bool) -> list[str]:
        cmd = [*self.train_prefix, "--config", job.base]
        for k, v in job.sets:
            cmd += ["--set", set_arg(k, v)]
        if not resume and not (self.exp / job.id / "metrics.json").is_file():  # a half-written folder without last.pth (crash in epoch 1) and the .running lock are
            cmd += ["--set", "output.overwrite=true"]  # replaced; a finished run is never overwritten
        cmd += ["--device", self.args.device]
        return cmd + (["--resume"] if resume else [])

    def env(self, gpu: int, **extra) -> dict:
        pp = os.environ.get("PYTHONPATH")
        return {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "PYTHONPATH": str(ROOT) + (f":{pp}" if pp else ""), **extra}

    def launch(self, job: Job, gpu: int, resume: bool):
        job.gpu = gpu
        job.started = job.started or time.time()
        ep = progress(self.exp / job.id)[0] if resume else 0
        self.set(job, "running", f"resumed from epoch {ep}" if resume else ("retry" if job.retried else ""))
        return self.spawn(job, self.train_cmd(job, resume), self.env(gpu), job.id)

    def spawn(self, job: Job, cmd: list, env: dict, log_name: str, timeout: float | None = None, account: bool = True):
        """Run cmd with its output appended to logs/sweep/<log_name>.log. -> (exit code, OOM in this attempt's output, last output line, the output).
        timeout: SIGKILL after that many seconds (exit code 124). account=False: the time is not added to job.seconds (preflight)."""
        log = self.logs / f"{log_name}.log"
        size = log.stat().st_size if log.exists() else 0
        t0 = time.time()
        job.attempt_start = t0 if account else None
        try:
            with open(log, "ab") as f:
                f.write(f"\n=== {dt.datetime.now():%Y-%m-%d %H:%M:%S} gpu {job.gpu}\n$ {shlex.join(cmd)}\n".encode())
                f.flush()
                proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
                rc = self.wait(proc, timeout)
        except OSError as exc:
            return 127, False, f"cannot start: {exc}", ""
        finally:
            if account:
                job.seconds += time.time() - t0
            job.attempt_start = None
        tail = log.read_bytes()[size:].decode(errors="replace")
        last = next((ln.strip() for ln in reversed(tail.splitlines()) if ln.strip()), "")
        return rc, bool(OOM.search(tail)), last[:160], tail

    def wait(self, proc, timeout: float | None = None) -> int:
        t0 = time.time()
        while True:
            try:
                return proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                if timeout and time.time() - t0 > timeout:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                    return 124
                if self.stop.is_set():
                    self.stop_at = self.stop_at or time.time()
                    try:
                        os.killpg(proc.pid, signal.SIGTERM if time.time() - self.stop_at < TERM_GRACE else signal.SIGKILL)
                    except ProcessLookupError:
                        pass

    # preflight
    def pf_cmd(self, job: Job) -> list[str]:
        """The command of the real run with a tiny schedule: 1 epoch of a few batches, an evaluation on a subset, own folder experiments/_preflight/<sweep pid>."""
        a = self.args
        sets = [*job.sets, ("id", PF + job.id), ("output.dir", str(self.pf_dir)), ("output.log_md", None), ("train.epochs", 1), ("train.warmup_epochs", 0),
                ("train.batches_per_epoch", a.preflight_batches), ("eval.every", 1), ("eval.max_query", a.preflight_queries), ("eval.max_gallery", a.preflight_gallery),
                ("output.overwrite", True)]
        cmd = [*self.train_prefix, "--config", job.base]
        for k, v in sets:
            cmd += ["--set", set_arg(k, v)]
        return cmd + ["--device", a.device]

    def pf_run(self, job: Job, gpu: int) -> None:
        a, t0 = self.args, time.time()
        while True:  # a short version of the GPU gate: a busy GPU means "not checked", never a failure
            free = gpu_free_mib(gpu)
            if self.stop.is_set() or free is None or free >= self.min_free:
                break
            if time.time() - t0 >= a.preflight_wait_seconds:
                job.pf = {"ok": None, "why": f"not checked: gpu {gpu} busy ({'free memory unknown' if free < 0 else f'{free} MiB free'})"}
                return
            self.stop.wait(a.poll_seconds)
        job.gpu = gpu
        self.set(job, "preflight")
        rc, oom, _, tail = self.spawn(job, self.pf_cmd(job), self.env(gpu), f"preflight_{job.id}", a.preflight_timeout, account=False)
        try:
            m = json.loads((self.pf_dir / (PF + job.id) / "metrics.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            m = None
        if self.stop.is_set():
            job.pf = {"ok": None, "why": "interrupted"}
        elif rc == 0 and m and m.get("best"):
            job.pf = {"ok": True, "why": "", "done": progress(self.exp / job.id)[0] if run_state(self.exp, job.id) == "resume" else 0, "seconds": round(time.time() - t0, 1),
                      "sec_per_batch": m.get("sec_per_batch") or 0.0, "peak_mem_mib": m.get("peak_mem_mib"), "train_images": m["train_images"],
                      "eval_seconds_per_image": m.get("eval_seconds_per_image")}
        else:
            why = f"timeout after {a.preflight_timeout:g} s" if rc == 124 else preflight.error_tail(tail) if rc else "ran but wrote no evaluated metrics.json"
            job.pf = {"ok": False, "why": ("oom: " if oom else "") + why, "seconds": round(time.time() - t0, 1)}
        job.gpu, job.status = None, "queued"

    def clean_preflight(self) -> None:
        shutil.rmtree(self.pf_dir, ignore_errors=True)
        try:
            self.pf_dir.parent.rmdir()  # only when no other (stale) preflight folder is left
        except OSError:
            pass

    def preflight(self) -> int | None:
        """Tiny real run of every run that is going to be started. Returns an exit code when the sweep must not go on (or only the preflight was asked)."""
        a = self.args
        self.clean_preflight()
        lines, todo = ps_lines(), []
        for j in self.jobs:
            lock = self.exp / j.id / ".running"
            why = ("skipped: no weights file" if j.skip else "finished" if run_state(self.exp, j.id) == "done" else
                   "running elsewhere" if (lock.is_file() and lock_alive(lock)) or any(runs_id(ln, j.id, self.exp) for ln in lines) else None)
            if why:
                j.pf = {"ok": None, "why": why}
            else:
                todo.append(j)
        say(f"preflight: a tiny real training + evaluation of {len(todo)} runs on {len(self.gpus)} GPU(s) ({a.preflight_batches} batches, "
            f"{a.preflight_queries} queries); the runs that fail are skipped")
        pending, lock = collections.deque(todo), threading.Lock()

        def work(gpu):
            while not self.stop.is_set():
                with lock:
                    job = pending.popleft() if pending else None
                if job is None:
                    return
                self.pf_run(job, gpu)

        threads = [threading.Thread(target=work, args=(g,), daemon=True) for g in self.gpus]
        for t in threads:
            t.start()
        for t in threads:
            while t.is_alive():
                t.join(0.5)
        self.clean_preflight()
        if self.stop.is_set():
            return 130
        failed = [j for j in todo if j.pf and j.pf["ok"] is False]
        for j in failed:
            self.set(j, f"preflight failed: {j.pf['why']}")
        self.queue = collections.deque(j for j in self.queue if j not in failed)
        peaks = [j.pf["peak_mem_mib"] for j in self.jobs if j.pf and j.pf.get("peak_mem_mib")]
        if self.args.min_free_auto and peaks:
            self.min_free = max(4096, int(1.3 * max(peaks) + 1024))
            self.min_free_note = f"auto: 1.3 x the largest measured peak {max(peaks):.0f} MiB + 1024, at least 4096"
            say(f"--min-free-mib auto: a GPU needs {self.min_free} MiB free ({self.min_free_note})")
        free = [f for f in (gpu_free_mib(g) for g in self.gpus) if f is not None and f >= 0]
        text = preflight.build(self.jobs, len(self.gpus), a.max_hours, min(free) if free else None)
        self.pf_head = text.split("\n| # | id |")[0]
        (self.exp / "preflight.md").write_text("# Sweep preflight\n\nThe preflight trains one fresh epoch of a few batches: it does NOT exercise `--resume` (covered by the unit tests only).\n\n" + text, encoding="utf-8")
        print(text, flush=True)
        self.save()
        if a.preflight_only:
            return 1 if failed else 0
        if failed and (a.preflight_strict or len(failed) == len(todo)):
            say("=" * 100)
            say(("PREFLIGHT FAILED for every run" if len(failed) == len(todo) else "PREFLIGHT FAILED (--preflight-strict)") + f": {len(failed)} of {len(todo)} runs; nothing is trained. "
                "See <experiments>/preflight.md and logs/sweep/preflight_<id>.log")
            say("=" * 100)
            return 2
        if failed:
            say("=" * 100)
            say(f"PREFLIGHT: {len(failed)} of {len(todo)} runs FAILED and are skipped: " + ", ".join(j.id for j in failed))
            say("=" * 100)
        return None

    # phases
    def prepare(self) -> None:
        """Runs that never start: no weights file (skipped loudly), already finished."""
        for j in list(self.queue):
            if j.skip:
                self.set(j, "skipped: " + j.skip)
            elif run_state(self.exp, j.id) == "done":
                write_meta(self.exp, j)
                self.set(j, "done", "finished before (metrics.json exists)")
            else:
                continue
            self.queue.remove(j)

    def train_all(self) -> None:
        threads = [threading.Thread(target=self.worker, args=(g,), name=f"gpu{g}", daemon=True) for g in self.gpus]
        for t in threads:
            t.start()
        for t in threads:
            while t.is_alive():
                t.join(0.5)  # the main thread stays responsive to SIGINT / SIGTERM
        for j in self.queue:  # left over after a stop / --max-hours / --gpu-wait-hours
            if j.status == "queued":
                j.status, j.note = (("not started (all GPUs busy too long)", "") if self.gave_up else ("not started (interrupted)", "") if self.stop.is_set()
                                    else ("not started (max-hours)", ""))

    def pick_gpu(self, job: Job) -> int | None:
        """The GPU with the most free memory, once it has min_free (the same gate as the runs); None when stopped."""
        while not self.stop.is_set():
            table = smi_table()
            if table is None:
                return self.gpus[0]
            best = max(self.gpus, key=lambda g: table.get(g, -1))
            if table.get(best, -1) >= self.min_free:
                return best
            if job.status != "waiting for gpu":
                self.set(job, "waiting for gpu", f"no GPU has {self.min_free} MiB free")
            self.stop.wait(self.args.poll_seconds)
        return None

    def full_evals(self) -> None:
        a = self.args
        ids = [i for i, _ in compare.rank(self.exp, {j.id for j in self.jobs}, a.top)]
        if not ids:
            say("no evaluated run: no full evaluation")
            return
        prefix = shlex.split(a.full_eval_cmd) if a.full_eval_cmd else [sys.executable, "-m", "problem_extractor.full_eval"]
        say(f"full evaluation of the {len(ids)} best runs: {ids}")
        for i in ids:
            self.jobs.append(Job(f"full_eval_{i}", "E", model=i, epochs=0, cmd=[
                *prefix, "--config", str(a.full_eval_config), "--encoder", "encoders.student:encode", "--model-name", i, "--work", str(a.work),
                "--device", a.device, "--batch", "64", "--temporal-problems-only", "--recovery-direction", "both"],
                env={"REID_WEIGHTS": str(self.exp / i / "best.pth"), "REID_DEVICE": a.device}, init=""))
        self.save()
        for j in [j for j in self.jobs if j.stage == "E"]:
            if self.stop.is_set():
                j.status = "not started (interrupted)"
                continue
            gpu = self.pick_gpu(j)
            if gpu is None:
                self.set(j, "not started (interrupted)")
                continue
            j.gpu, j.started = gpu, time.time()
            self.set(j, "running")
            rc, _, last, _ = self.spawn(j, j.cmd, self.env(gpu, **j.env), j.id)
            if self.stop.is_set():
                self.set(j, "interrupted")
            else:
                self.set(j, "done" if rc == 0 else "failed", f"{'' if rc == 0 else f'exit {rc}: '}{last}")

    def run(self) -> int:
        self.logs.mkdir(parents=True, exist_ok=True)
        self.exp.mkdir(parents=True, exist_ok=True)
        link_shared(self.exp, Path(self.args.shared_dir))
        if not try_lock(self.lock_path, ("distill.sweep",)):
            try:
                info = json.loads(self.lock_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                info = {}
            die(f"another sweep is running on {self.exp}: pid {info.get('pid')} on {info.get('host')} since {info.get('started')} ({self.lock_path}). Wait for it, stop it "
                "(kill <pid>), or use another --experiments folder. If it is dead (another host, crashed), delete the lock file.")
        main_thread = threading.current_thread() is threading.main_thread()
        old = {s: signal.signal(s, lambda *_: self.stop.set()) for s in (signal.SIGINT, signal.SIGTERM)} if main_thread else {}
        ticker_stop = threading.Event()

        def tick():
            while not ticker_stop.wait(self.args.refresh_seconds):
                self.save()

        ticker = threading.Thread(target=tick, daemon=True)
        try:
            self.save()
            ticker.start()
            self.prepare()
            if self.args.preflight:
                code = self.preflight()
                if code is not None:
                    return code
            self.train_all()
            self.save()
            if self.gave_up:
                return 3
            if not self.stop.is_set():
                try:
                    compare.main(["--experiments", str(self.exp), "--md", str(self.exp / "compare.md")])
                except (SystemExit, Exception) as exc:
                    say(f"no compare.md: {exc}")
                try:
                    compare_osnet.main(["--experiments", str(self.exp), "--out", str(self.exp / "osnet_report.md"), "--plots"])
                except (SystemExit, Exception) as exc:  # the report must never fail the sweep
                    say(f"no osnet_report.md: {exc}")
                if self.args.top:
                    self.full_evals()
        finally:
            ticker_stop.set()
            self.save()
            unlock(self.lock_path)
            for s, h in old.items():
                signal.signal(s, h)
        failed = [j.id for j in self.jobs if j.status.startswith(("failed", "preflight failed"))]
        say(("interrupted: " if self.stop.is_set() else "finished: ") + ", ".join(f"{n} {s}" for s, n in collections.Counter(j.status for j in self.jobs).items())
            + f". Status: {self.status_path}")
        return 130 if self.stop.is_set() else 1 if failed else 0


# ---- CLI -------------------------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m distill.sweep", description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep", default=str(ROOT / "configs/distill/sweep.yaml"), help="the runs list (default configs/distill/sweep.yaml)")
    ap.add_argument("--gpus", type=int, nargs="+", help="GPU ids, one job at a time on each (default: all that nvidia-smi reports, else 0)")
    ap.add_argument("--max-hours", type=float, help="stop launching new runs after this many hours (running ones finish)")
    ap.add_argument("--epochs", type=int, default=60, help="train.epochs of every run (default 60; the manual runs use 120); warmup = min(5, epochs // 10)")
    ap.add_argument("--stages", nargs="+", help="only these stages (O1 .. O5, A; the prefix O selects O1..O5)")
    ap.add_argument("--max-runs", type=int, help="only the first N runs of the (filtered) queue")
    ap.add_argument("--seed", type=int, help="train every run with this seed (id suffix __s<S>); the runs of the yaml that set a seed themselves are dropped")
    ap.add_argument("--only", nargs="+", metavar="ID", help="only these run ids")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and the first command, run nothing")
    ap.add_argument("--label-map", default=str(ROOT / "experiments/label_map.json"), help="data.label_map of every run (distill.check_labels --write-map)")
    ap.add_argument("--min-free-mib", default="auto", help="a GPU must have this much free memory before a run starts there; auto (default) = 12000 until the preflight, then "
                    "1.3 x the largest measured peak memory + 1024 MiB (at least 4096)")
    ap.add_argument("--gpu-wait-hours", type=float, help="exit with code 3 when ALL GPUs have stayed busy for this long (default: wait forever); nothing is lost, rerun later")
    ap.add_argument("--allow-scratch", action="store_true", help="train the runs whose backbone has no pretrained weights file from random weights (default: skip them)")
    ap.add_argument("--top", type=int, help="after training: full_eval of the N runs with the best VeRi mAP (needs --full-eval-config and --work)")
    ap.add_argument("--full-eval-config", help="config yaml of problem_extractor.full_eval")
    ap.add_argument("--work", help="work folder of full_eval (the same for all models)")
    ap.add_argument("--experiments", default=str(ROOT / "experiments" / "sweep"), help="experiment folder of the sweep (output.dir of every run; default experiments/sweep, "
                    "so manual runs in experiments/ never mix in)")
    ap.add_argument("--logs", default=str(ROOT / "logs/sweep"), help="folder of the per-run logs")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="extra distill.train override for every run (repeatable)")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="--device of distill.train (default cuda)")
    ap.add_argument("--no-preflight", dest="preflight", action="store_false", help="skip the preflight (a tiny real run of every run before the long one)")
    ap.add_argument("--preflight-only", action="store_true", help="run only the preflight, write <experiments>/preflight.md and exit")
    ap.add_argument("--preflight-strict", action="store_true", help="abort before training when any preflight fails (default: skip only the failed runs)")
    for name, default, typ in (("--preflight-batches", 4, int), ("--preflight-queries", 100, int), ("--preflight-gallery", 800, int)):
        ap.add_argument(name, type=typ, default=default, help=f"preflight: {name[12:]} (default {default})")
    for name, default in (("--preflight-timeout", 900.0), ("--preflight-wait-seconds", 600.0), ("--poll-seconds", 60.0), ("--refresh-seconds", 30.0),
                          ("--pause-seconds", 1800.0), ("--pause-window", 600.0)):
        ap.add_argument(name, type=float, default=default, help=argparse.SUPPRESS)
    ap.add_argument("--shared-dir", default=str(ROOT / "experiments"), help=argparse.SUPPRESS)  # where teacher_reference.json / label_map.json are linked from
    ap.add_argument("--train-cmd", help=argparse.SUPPRESS)  # tests: replaces `python -m distill.train`
    ap.add_argument("--full-eval-cmd", help=argparse.SUPPRESS)  # tests: replaces `python -m problem_extractor.full_eval`
    args = ap.parse_args(argv)
    if args.epochs < 1:
        ap.error("--epochs must be >= 1")
    args.min_free_auto = str(args.min_free_mib).lower() == "auto"
    if args.min_free_auto:
        args.min_free_mib = 12000
    else:
        try:
            args.min_free_mib = int(args.min_free_mib)
        except ValueError:
            ap.error("--min-free-mib must be a number of MiB or auto")
    if args.top is not None and not (args.top >= 1 and args.full_eval_config and args.work):
        ap.error("--top N needs N >= 1, --full-eval-config and --work")
    exp, logs, args.label_map, sweep_file = (Path(p).expanduser().resolve() for p in (args.experiments, args.logs, args.label_map, args.sweep))
    args.label_map = str(args.label_map)
    for name in ("full_eval_config", "work"):  # full_eval runs from the repo root: absolute paths
        if getattr(args, name):
            setattr(args, name, str(Path(getattr(args, name)).expanduser().resolve()))
    if not sweep_file.is_file():
        die(f"sweep file {sweep_file} not found")
    jobs = build_plan(sweep_file, ROOT, exp, args.epochs, args.label_map, args.stages, args.only, list(train.parse_sets(args.set).items()), args.seed, args.max_runs,
                      args.allow_scratch)
    if args.gpus:
        validate_gpus(args.gpus)
    gpus = args.gpus or default_gpus()
    launch = os.environ.get("SWEEP_LAUNCH") or (f"cd {shlex.quote(os.getcwd())} && PYTHONPATH={shlex.quote(str(ROOT))} {shlex.quote(sys.executable)} -m distill.sweep "
                                              f"{shlex.join(argv if argv is not None else sys.argv[1:])}")
    sw = Sweep(jobs, args, gpus, exp, logs, launch)
    sw.weights_note = weights_report(jobs)
    if sw.weights_note:
        print(sw.weights_note, flush=True)
    if args.dry_run:
        stages = list(dict.fromkeys(j.stage for j in jobs))
        per = ", ".join(f"{st} {sum(1 for j in jobs if j.stage == st)}" + (f" ({sum(1 for j in jobs if j.stage == st and j.skip)} skipped: no weights file)"
                                                                           if any(j.stage == st and j.skip for j in jobs) else "") for st in stages)
        todo = [j for j in jobs if not j.skip]
        print(f"{len(jobs)} runs ({per}); {len(todo)} would be trained, {len(jobs) - len(todo)} skipped for missing weights; {sum(j.epochs for j in todo)} epochs in total; "
              f"gpus {gpus}; label map {args.label_map}{'' if Path(args.label_map).is_file() else '  (MISSING: write it first)'}; experiments folder {exp}")
        print(plan_table(jobs, exp))
        print("\nfirst command (CUDA_VISIBLE_DEVICES=<gpu>):\n  " + shlex.join(sw.train_cmd(jobs[0], False)))
        print(f"\ncost = runs x epochs x epoch time: {sum(j.epochs for j in todo)} epochs over {len(gpus)} GPU(s); the preflight (scripts/run_sweep.sh --preflight-only) measures the epoch time "
              "of every run and prints the estimate per stage.")
        return 0
    if not Path(args.label_map).is_file():
        die(f"label map {args.label_map} does not exist: python -m distill.check_labels --data-root $VERI_ROOT --device cuda --n 6000 --write-map {args.label_map}")
    if args.top and not Path(args.full_eval_config).is_file():
        die(f"--full-eval-config {args.full_eval_config} does not exist")
    return sw.run()


if __name__ == "__main__":
    sys.exit(main())
