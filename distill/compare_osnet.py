"""Report over all finished OSNet runs of the sweep (VeRi results only).

    python -m distill.compare_osnet [--experiments experiments/sweep] [--out experiments/sweep/osnet_report.md] [--plots] [--baseline osnet_x0_5_e128] [--noise 0.5]

Reads experiments/sweep/<id>/metrics.json (student backbone osnet*, finished, evaluated), the sweep's experiments/sweep/<id>/sweep_meta.json (stage, axis, value, baseline,
config_id, seed, init; a run without it is axis "other"), experiments/sweep/sweep_status.md (missing / failed / skipped runs) and experiments/sweep/teacher_reference.json (linked by the sweep).
Sections: 1 ranked table of all runs with the delta to the baseline; 2 one table per axis (baseline row first, best value marked); 3 what matters: per axis
best / worst value and the spread in mAP points, flagged only when a delta exceeds the noise threshold; 4 the teacher gap; 5 Pareto frontiers (mAP vs deploy
parameters, mAP vs embedding size; --plots also writes PNGs next to the report when matplotlib is installed); 6 runs that are missing, unfinished or failed.
Seed noise: the sweep trains the baseline with ONE seed (plus `__s1`, `__s2` repeats right after stage O1); runs with the same config_id and different seeds are
averaged in the axis tables. The threshold is --noise (mAP points), default 2 x the standard deviation of the baseline's seeds when it has >= 2, else 0.5.
Runs with another number of epochs (or scratch instead of ImageNet init) than the baseline are listed apart, without deltas, and do not enter the baseline mean, the noise or the Pareto frontier.
Single runs are noisy: a delta below the threshold is NOT evidence of an effect.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import yaml

AXES = ["width_embed", "loss", "input", "optim", "data_init", "seed", "other"]
AXIS_TITLES = {"width_embed": "width x embedding size", "loss": "losses", "input": "input size", "optim": "optimisation", "data_init": "data / initialisation",
               "seed": "seeds (noise)", "other": "other runs"}
DEFAULT_NOISE = 0.5


def _read(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def load_runs(exp: Path) -> tuple[list[dict], list[str]]:
    """-> (finished evaluated OSNet runs, ids of OSNet runs with metrics.json that are unfinished / not evaluated)."""
    runs, skipped = [], []
    for path in sorted(exp.glob("*/metrics.json")):
        m = _read(path)
        if not m or not str(m.get("student", {}).get("backbone", "")).startswith("osnet"):
            continue
        if not m.get("finished") or (m.get("best") or {}).get("mAP") is None:
            skipped.append(m["id"])
            continue
        meta = _read(path.parent / "sweep_meta.json") or {}
        cfg = {}
        try:
            cfg = yaml.safe_load((path.parent / "config.yaml").read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError):
            pass
        st = cfg.get("student", {})
        init = meta.get("init") or ("imagenet (file)" if st.get("pretrained_path") else "imagenet" if st.get("pretrained") else "scratch" if st else "-")
        best, p = m["best"], m.get("params") or {}
        h, w = m["input_size"]
        runs.append({"id": m["id"], "axis": meta.get("axis", "other"), "value": str(meta.get("value", m["id"])), "stage": meta.get("stage", "-"),
                     "baseline": bool(meta.get("baseline")), "config_id": meta.get("config_id", m["id"]), "seed": meta.get("seed", cfg.get("seed", 0)),
                     "embed": m.get("embed_dim") or m.get("feat_dim"), "input": f"{h}x{w}", "total": p.get("total"), "deploy": p.get("deploy"),
                     "epoch": best.get("epoch"), "mAP": best["mAP"], "r1": best.get("rank1"), "r5": best.get("rank5"), "r10": best.get("rank10"),
                     "minutes": (m.get("seconds") or 0) / 60, "init": init, "init_kind": "scratch" if str(init).startswith("scratch") else "imagenet",
                     "epochs": m.get("epochs") or m.get("epochs_done")})
    return runs, skipped


def comparable(runs: list[dict], b0: dict | None) -> list[dict]:
    """The runs that may be compared with the baseline run b0: same number of epochs and same kind of initialisation (a 30-epoch or a scratch run is not a delta)."""
    if not b0:
        return list(runs)
    return [r for r in runs if r["epochs"] == b0["epochs"] and r["init_kind"] == b0["init_kind"]]


def groups(runs: list[dict]) -> list[dict]:
    """One record per config_id: the seeds averaged (n, std in mAP points); the first run's descriptive fields."""
    by: dict[str, list[dict]] = {}
    for r in runs:
        by.setdefault(r["config_id"], []).append(r)
    out = []
    for cid, rs in by.items():
        first = min(rs, key=lambda r: (r["seed"], r["id"]))
        g = {**first, "id": first["id"] if len(rs) == 1 else cid, "n": len(rs), "ids": [r["id"] for r in rs]}
        for k in ("mAP", "r1", "r5", "r10"):
            vals = [r[k] for r in rs if r[k] is not None]
            g[k] = statistics.mean(vals) if vals else None
        g["std"] = statistics.stdev([r["mAP"] * 100 for r in rs]) if len(rs) > 1 else None
        out.append(g)
    return out


def pareto(items: list[dict], x: str) -> list[dict]:
    """Non-dominated runs: no other run has x <= and mAP >= with one strict. Sorted by x."""
    pts = [i for i in items if i.get(x) is not None]
    front = [a for a in pts if not any(b is not a and b[x] <= a[x] and b["mAP"] >= a["mAP"] and (b[x] < a[x] or b["mAP"] > a["mAP"]) for b in pts)]
    return sorted(front, key=lambda r: (r[x], -r["mAP"]))


def status_rows(exp: Path) -> list[tuple[str, str, str, str]]:
    """(id, stage, status, note) of every row of sweep_status.md."""
    try:
        lines = (exp / "sweep_status.md").read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    rows = []
    for ln in lines:
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if ln.startswith("| ") and len(c) >= 11 and c[0] != "id" and not set(c[0]) <= set("-"):
            rows.append((c[0], c[1], c[2], c[-1]))
    return rows


def _pt(v, d=2) -> str:
    return "-" if v is None else f"{v * 100:.{d}f}"


def _dl(v, base) -> str:
    return "-" if v is None or base is None else f"{(v - base) * 100:+.2f}"


def _m(v) -> str:
    return "-" if v is None else f"{v / 1e6:.2f}"


def _table(head: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]


def report(exp: Path, baseline: str = "osnet_x0_5_e128", noise: float | None = None, plots: list[str] | None = None) -> str:
    runs, unfinished = load_runs(exp)
    if not runs:
        raise SystemExit(f"no finished OSNet run with an evaluation in {exp}/*/metrics.json")
    b0 = min((r for r in runs if r["id"] == baseline or r["config_id"] == baseline), key=lambda r: (r["seed"], r["id"]), default=None)
    comp = comparable(runs, b0)
    other = [r for r in runs if r not in comp]  # other epochs / other initialisation than the baseline: no delta, no noise, no mean
    gs = groups(comp)
    base = next((g for g in gs if baseline in g["ids"] or g["config_id"] == baseline), None)
    bmap, br1 = (base["mAP"], base["r1"]) if base else (None, None)
    if noise is None:
        noise = 2 * base["std"] if base and base["std"] else DEFAULT_NOISE
        noise_src = f"2 x the std of the baseline over {base['n']} seeds ({base['std']:.2f})" if base and base["std"] else "the default 0.5 (the baseline has ONE seed: the real noise is unknown)"
    else:
        noise_src = "given by --noise"
    out = [f"# OSNet report ({len(runs)} finished runs, {len(gs)} configs)", "",
           f"Baseline `{baseline}`: " + (f"mAP {_pt(bmap)} R1 {_pt(br1)}" if base else "NOT FINISHED, no deltas") + f". Noise threshold {noise:.2f} mAP points: {noise_src}. "
           "A single run has seed noise; deltas below the threshold are not evidence of an effect.", ""]

    ranked = sorted(comp, key=lambda r: -r["mAP"])
    out += [f"## 1. OSNet runs comparable with the baseline ({b0['epochs']} epochs, {b0['init_kind']} init), ranked by mAP" if b0 else "## 1. All OSNet runs, ranked by mAP", ""]
    head = ["#", "id", "axis", "value", "epochs", "embed", "input", "params total (M)", "params deploy (M)", "best epoch", "mAP", "R1", "R5", "R10", "dmAP", "dR1", "train min", "init"]
    row = lambda i, r, d: [i, r["id"], r["axis"], r["value"], r["epochs"], r["embed"], r["input"], _m(r["total"]), _m(r["deploy"]), r["epoch"], _pt(r["mAP"]), _pt(r["r1"]), _pt(r["r5"]),
                           _pt(r["r10"]), _dl(r["mAP"], bmap) if d else "n/a", _dl(r["r1"], br1) if d else "n/a", f"{r['minutes']:.0f}", r["init"]]
    out += _table(head, [row(i, r, True) for i, r in enumerate(ranked, 1)])
    if other:
        out += ["", f"### Not comparable with the baseline (other number of epochs or other initialisation): no delta, not in the axis tables, the noise or the Pareto frontier", ""]
        out += _table(head, [row(i, r, False) for i, r in enumerate(sorted(other, key=lambda r: -r["mAP"]), 1)])

    out += ["", "## 2. One table per axis (the baseline first; deltas in points versus the baseline)", ""]
    summary = []
    for axis in [a for a in AXES if any(g["axis"] == a for g in gs)] + sorted({g["axis"] for g in gs} - set(AXES)):
        rows = sorted((g for g in gs if g["axis"] == axis and g is not base), key=lambda g: -g["mAP"])
        if not rows:
            continue
        best = rows[0]
        table = [[("**best** " if g is best and len(rows) > 1 else "") + g["value"], g["id"] + (f" (+{g['n'] - 1} seeds)" if g["n"] > 1 else ""), _pt(g["mAP"]),
                  _pt(g["r1"]), _dl(g["mAP"], bmap), _dl(g["r1"], br1), "yes" if base and abs(g["mAP"] - bmap) * 100 > noise else "no", g["embed"], g["input"], _m(g["deploy"])] for g in rows]
        if base:
            table.insert(0, [f"{base['value']} (baseline)", base["id"], _pt(bmap), _pt(br1), "0.00", "0.00", "-", base["embed"], base["input"], _m(base["deploy"])])
        out += [f"### {AXIS_TITLES.get(axis, axis)} (axis `{axis}`)", ""]
        out += _table(["value", "id", "mAP", "R1", "dmAP", "dR1", f"abs(d) > {noise:.2f}?", "embed", "input", "deploy (M)"], table) + [""]
        vals = [g["mAP"] for g in rows] + ([bmap] if base else [])
        summary.append((axis, rows[0], rows[-1], (max(vals) - min(vals)) * 100, rows))

    out += ["## 3. What matters", "",
            f"Spread = best minus worst mAP of the axis (baseline included), in points. Meaningful = some value differs from the baseline by more than {noise:.2f} points. "
            "The sweep has ONE seed per config unless seed repeats exist: treat everything near the threshold as undecided.", ""]
    srows = []
    for axis, best, worst, spread, rows in sorted(summary, key=lambda t: -t[3]):
        d_best, d_worst = (best["mAP"] - bmap) * 100 if base else None, (worst["mAP"] - bmap) * 100 if base else None
        meaningful = base is not None and max(abs(d_best), abs(d_worst)) > noise
        srows.append([axis, f"{best['value']} ({d_best:+.2f})" if base else best["value"], f"{worst['value']} ({d_worst:+.2f})" if base else worst["value"], f"{spread:.2f}",
                      "MEANINGFUL" if meaningful else "within noise" if base else "no baseline"])
    out += _table(["axis", "best value (dmAP)", "worst value (dmAP)", "spread (mAP points)", "verdict"], srows)
    seeded = [g for g in gs if g["n"] > 1]
    if seeded:
        out += ["", "Seed repeats: " + "; ".join(f"`{g['config_id']}` n={g['n']} mAP {_pt(g['mAP'])} std {g['std']:.2f} points" for g in seeded)]

    out += ["", "## 4. Teacher", ""]
    t = _read(exp / "teacher_reference.json")
    top = ranked[0]
    if t:
        cmc = {int(k): v for k, v in t["CMC"].items()}
        out += _table(["model", "mAP", "R1", "R5", "R10"], [["teacher (2048-d)", _pt(t["mAP"]), _pt(cmc.get(1)), _pt(cmc.get(5)), _pt(cmc.get(10))],
                                                          [f"best OSNet `{top['id']}`", _pt(top["mAP"]), _pt(top["r1"]), _pt(top["r5"]), _pt(top["r10"])],
                                                          ["gap (points)", _dl(top["mAP"], t["mAP"]), _dl(top["r1"], cmc.get(1)), _dl(top["r5"], cmc.get(5)), _dl(top["r10"], cmc.get(10))]])
    else:
        out += ["No teacher_reference.json in the sweep folder (python -m distill.eval_veri --model teacher ... --out experiments/teacher_reference.json; the sweep links it)."]

    out += ["", "## 5. Pareto frontiers (higher mAP, fewer parameters / smaller embedding)", ""]
    for x, title, fmt in (("deploy", "deploy parameters", _m), ("embed", "embedding size", str)):
        out += [f"mAP vs {title}: non-dominated runs", ""]
        out += _table(["id", title if x == "embed" else "deploy params (M)", "mAP", "R1"], [[r["id"], fmt(r[x]), _pt(r["mAP"]), _pt(r["r1"])] for r in pareto(comp, x)]) + [""]
    for png in plots or []:
        out += [f"![{Path(png).stem}]({Path(png).name})"]

    out += ["", "## 6. Missing, unfinished and failed runs", ""]
    done_ids = {r["id"] for r in runs}
    bad = [(i, st, status, note) for i, st, status, note in status_rows(exp) if i.startswith("osnet") and status != "done" and i not in done_ids]
    bad_ids = {b[0] for b in bad}
    extra = [(i, "-", "metrics.json present but unfinished / without evaluation", "") for i in unfinished if i not in bad_ids]
    out += _table(["id", "stage", "status", "note"], [list(b) for b in bad + extra]) if bad + extra else ["None: every OSNet run of the status file is finished."]
    return "\n".join(out) + "\n"


def plot(exp: Path, out_stem: Path, baseline: str, noise: float | None) -> list[str]:
    """PNGs: delta per axis (bars), mAP vs deploy params (frontier line), mAP vs embedding size. [] when matplotlib is missing."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    runs, _ = load_runs(exp)
    runs = comparable(runs, min((r for r in runs if r["id"] == baseline or r["config_id"] == baseline), key=lambda r: (r["seed"], r["id"]), default=None))
    gs = groups(runs)
    base = next((g for g in gs if baseline in g["ids"] or g["config_id"] == baseline), None)
    paths = []
    if base:
        rows = [(g["axis"], g["value"], (g["mAP"] - base["mAP"]) * 100) for g in gs if g is not base]
        rows.sort(key=lambda r: (AXES.index(r[0]) if r[0] in AXES else 99, -r[2]))
        thr = noise if noise is not None else (2 * base["std"] if base["std"] else DEFAULT_NOISE)
        fig, ax = plt.subplots(figsize=(8, max(3, 0.28 * len(rows))))
        colors = {a: f"C{i}" for i, a in enumerate(AXES)}
        ax.barh([f"{a}: {v}" for a, v, _ in rows], [d for *_, d in rows], color=[colors.get(a, "gray") for a, *_ in rows])
        for sign in (-1, 1):
            ax.axvline(sign * thr, color="k", ls=":", lw=1)
        ax.axvline(0, color="k", lw=1)
        ax.invert_yaxis()
        ax.set_xlabel(f"delta mAP vs {base['id']} (points); dotted: noise threshold")
        fig.tight_layout()
        paths.append(f"{out_stem}_delta.png")
        fig.savefig(paths[-1], dpi=110)
        plt.close(fig)
    for x, label, suffix, logx in (("deploy", "deploy parameters (M)", "params", True), ("embed", "embedding size", "embed", False)):
        pts = [r for r in runs if r.get(x) is not None]
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.scatter([r[x] / (1e6 if x == "deploy" else 1) for r in pts], [r["mAP"] * 100 for r in pts], s=18)
        front = pareto(pts, x)
        ax.step([r[x] / (1e6 if x == "deploy" else 1) for r in front], [r["mAP"] * 100 for r in front], where="post", color="C3", label="Pareto frontier")
        for r in front:
            ax.annotate(r["id"].replace("osnet_", ""), (r[x] / (1e6 if x == "deploy" else 1), r["mAP"] * 100), fontsize=6)
        if logx:
            ax.set_xscale("log")
        ax.set_xlabel(label)
        ax.set_ylabel("VeRi mAP (%)")
        ax.legend()
        fig.tight_layout()
        paths.append(f"{out_stem}_{suffix}.png")
        fig.savefig(paths[-1], dpi=110)
        plt.close(fig)
    return paths


def main(argv=None) -> str:
    ap = argparse.ArgumentParser(prog="python -m distill.compare_osnet", description=__doc__.split("\n")[0])
    ap.add_argument("--experiments", default="experiments/sweep", help="the sweep folder (default experiments/sweep)")
    ap.add_argument("--out", help="markdown report (default <experiments>/osnet_report.md)")
    ap.add_argument("--plots", action="store_true", help="also write PNGs next to the report (needs matplotlib)")
    ap.add_argument("--baseline", default="osnet_x0_5_e128")
    ap.add_argument("--noise", type=float, help="mAP points below which a delta is noise (default 2 x the baseline's seed std, else 0.5)")
    a = ap.parse_args(argv)
    exp = Path(a.experiments)
    out = Path(a.out) if a.out else exp / "osnet_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    pngs = plot(exp, out.with_suffix(""), a.baseline, a.noise) if a.plots else []
    if a.plots and not pngs:
        print("matplotlib is not installed: no plots")
    text = report(exp, a.baseline, a.noise, pngs)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"OSNet report: {out}" + (f" (+ {len(pngs)} plots)" if pngs else ""))
    return text


if __name__ == "__main__":
    main()
