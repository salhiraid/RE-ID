"""Sweep preflight: the time estimate of a run from a tiny real training, the schedule simulation and the markdown tables (pure functions, no processes).

estimate(): train seconds = remaining epochs x batches per epoch x steady seconds per batch (the first batch of the preflight, which carries the worker
start-up and the cudnn autotune, is excluded by distill.train); evaluation seconds = evaluations x 13,257 VeRi images x measured seconds per image
(1,678 queries + 11,579 gallery); batches per epoch = train.batches_per_epoch or images // (p * k) like the sampler. schedule(): the runs in queue order,
each on the GPU that is free first. Both are informational: the epoch time on a GPU that is shared with other jobs will differ.
"""
from __future__ import annotations

import heapq
import re
import statistics

VERI_EVAL_IMAGES = 1678 + 11579
ERROR_LINE = re.compile(r"Error|Exception|error:|assert|failed|Killed|Traceback|timeout", re.I)


def n_evals(first: int, last: int, every: int) -> int:
    """Evaluations in epochs first+1..last: every `every`-th and the last one (0 = never)."""
    return 0 if every <= 0 else sum(1 for e in range(first + 1, last + 1) if e % every == 0 or e == last)


def estimate(epochs: int, done: int, p: int, k: int, bpe_cfg, every: int, pf: dict) -> dict:
    bpe = bpe_cfg or max(1, pf["train_images"] // (p * k))
    left = max(0, epochs - done)
    train_s = left * bpe * pf["sec_per_batch"]
    eval_s = n_evals(done, epochs, every) * VERI_EVAL_IMAGES * (pf.get("eval_seconds_per_image") or 0.0)
    return {"bpe": bpe, "train_s": train_s, "eval_s": eval_s, "total_s": train_s + eval_s}


def schedule(durations: list[float], n_gpus: int, max_seconds: float | None = None) -> list[tuple[float, float] | None]:
    """List scheduling in queue order: (start, end) seconds per run; None = would not be started (the start is at or after max_seconds)."""
    free = [0.0] * max(1, n_gpus)
    heapq.heapify(free)
    out = []
    for d in durations:
        t = heapq.heappop(free)
        if max_seconds is not None and t >= max_seconds:
            heapq.heappush(free, t)
            out.append(None)
            continue
        heapq.heappush(free, t + d)
        out.append((t, t + d))
    return out


def error_tail(text: str) -> str:
    """The line of a failed run's output that says why: the last one that looks like an error, else the last one."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for ln in reversed(lines):
        if ERROR_LINE.search(ln):
            return ln[:200]
    return lines[-1][:200] if lines else "no output"


def _h(s) -> str:
    return "-" if s is None else f"{s / 3600:.2f}" if s < 36000 else f"{s / 3600:.1f}"


def build(jobs, n_gpus: int, max_hours: float | None = None, free_mib: int | None = None) -> str:
    """Markdown of the preflight: per-run table, per-stage cumulative ETA, warnings. Sets job.est / job.sched on every job."""
    run = []  # the runs that will be started: preflight ok, or not checked
    for j in jobs:
        j.est = j.sched = None
        if j.pf and j.pf.get("ok"):
            j.est = estimate(j.epochs, j.pf.get("done", 0), j.p, j.k, j.bpe_cfg, j.eval_every, j.pf)
        if j.pf and j.pf.get("ok") is not False and not str(j.pf.get("why")).startswith(("finished", "running elsewhere", "skipped")):
            run.append(j)
    known = [j.est["total_s"] for j in run if j.est]
    fill = statistics.mean(known) if known else 0.0  # a run that was not checked counts with the mean of the others
    sched = schedule([j.est["total_s"] if j.est else fill for j in run], n_gpus, max_hours * 3600 if max_hours else None)
    for j, s in zip(run, sched):
        j.sched = s
    total = sum(j.est["total_s"] if j.est else fill for j in run)
    makespan = max((s[1] for s in sched if s), default=0.0)
    warn = []
    rows = ["| # | id | stage | preflight | s/batch | peak MiB | batches/epoch | epochs | train h | eval h | total h | starts at h | ends at h | fits max-hours |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, j in enumerate(jobs, 1):
        pf, e = j.pf or {}, j.est
        verdict = ("ok" if pf.get("ok") else f"FAILED: {pf.get('why')}" if pf.get("ok") is False else pf.get("why", "-"))
        fits = "-" if not max_hours or j not in run else "yes" if j.sched else "NO (not started)"
        peak = pf.get("peak_mem_mib")
        if peak and free_mib is not None and peak > free_mib:
            warn.append(f"{j.id}: peak {peak:.0f} MiB is above the {free_mib} MiB currently free on the emptiest GPU: it may run out of memory")
        rows.append(f"| {i} | {j.id} | {j.stage} | {verdict} | {pf.get('sec_per_batch', '-')} | {'-' if peak is None else f'{peak:.0f}'} | {e['bpe'] if e else '-'} | {j.epochs} | "
                    f"{_h(e and e['train_s'])} | {_h(e and e['eval_s'])} | {_h(e and e['total_s'])} | {_h(j.sched and j.sched[0])} | {_h(j.sched and j.sched[1])} | {fits} |")
    stages = list(dict.fromkeys(j.stage for j in jobs))
    srows = ["| stage | runs | sum h | cumulative sum / GPUs h | ready at h (simulated) | fits max-hours |", "|---|---|---|---|---|---|"]
    cum = 0.0
    for st in stages:
        sj = [j for j in run if j.stage == st]
        s_sum = sum(j.est["total_s"] if j.est else fill for j in sj)
        cum += s_sum
        ends = [j.sched[1] for j in sj if j.sched]
        started = sum(1 for j in sj if j.sched)
        fits = "-" if not max_hours or not sj else "yes" if started == len(sj) else "NO" if started == 0 else f"partly ({started}/{len(sj)} started)"
        srows.append(f"| {st} | {len(sj)} of {sum(1 for j in jobs if j.stage == st)} | {_h(s_sum)} | {_h(cum / n_gpus)} | {_h(max(ends) if ends else None)} | {fits} |")
    failed = [j for j in jobs if j.pf and j.pf.get("ok") is False]
    head = [f"Estimated sweep: {len(run)} runs to do, {_h(total)} GPU-hours in total = {_h(total / n_gpus)} h on {n_gpus} GPU(s) (sum / GPUs), "
            f"{_h(makespan)} h with the queue simulated" + (f"; --max-hours {max_hours:g}: {sum(1 for s in sched if s is None)} runs would not be started" if max_hours else "")
            + ". Estimates come from a 4-batch preflight on the real GPU (steady batch speed + evaluation speed); real epoch times vary with the GPU load, so treat them as +-30%."]
    if failed:
        head.append(f"**{len(failed)} PREFLIGHT FAILURES (skipped): " + "; ".join(f"{j.id}: {j.pf['why']}" for j in failed) + "**")
    return "\n".join(head + [""] + [f"Warning: {w}" for w in warn] + ([""] if warn else []) + srows + [""] + rows) + "\n"
