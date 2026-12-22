---
name: full-eval-recovery
description: Run only the recovery (post-event re-link) evaluation from existing kit templates: after a swap or switch at frame T, match the crops of the next 10 frames against the history of the tracks before T (gallery sampled from the start / mid / end of each history) and count how many tracker errors re-ID corrects and how many correct assignments it breaks. Use when asked to re-run, tune, or read the recovery evaluation, recovery_eval, the corrected / harmed numbers, or the recovery sheets.
---

# Recovery (post-event re-link) evaluation alone

Needs a finished `full-eval-run` for the model (templates exist). Run from the repo root. Contract: `docs/FULL_EVAL.md` section 4c.

Question: after a swap or switch at T, can re-ID put the post-event crops back on the right history track, and what does that change
compared with the tracker's own assignment? Queries = the crops of frames T..T+9 (`--post-frames`, `--post-offset`) of the involved
hypotheses (`--post-queries all`: every hypothesis); gallery = every hypothesis with a crop in T-60..T-1 (`--history-window`), each
represented by 2 crops (`--per-part`) from each of 3 contiguous parts (`--parts`: start / mid / end) of its history.

```bash
python -m problem_extractor.recovery_eval \
  --dataset /home/Raid/Data/fe_out/track_set \
  --templates /home/Raid/Data/fe_work/templates/transreid__letterbox \
  --out /home/Raid/Data/fe_work/recovery_manual \
  --videos-dir <videos_dir from the config> --annotation-dir <annotation_dir from the config>
```
Other options: `--post-frames 10 --post-offset 0 --history-window 60 --parts 3 --per-part 2 --post-queries involved|all`,
`--gate-m 3 --gate-speed-mps 40` (distance gate, diagnostic), `--sheet-queries 6 --no-sheets --max-sheets N --no-plots`.
`--out` must be a **new** folder. Through `full_eval` (writes to `<work>/recovery/<model>__<preproc>/`, skip marker `report.md`; videos and
annotations come from the config, the gate from `--gate-road-m` / `--gate-road-speed-mps`; options `--recovery-post-frames`,
`--recovery-history-window`, `--recovery-parts`, `--recovery-per-part`, `--recovery-queries`, `--recovery-no-sheets`, `--recovery-max-sheets`,
all part of its rerun check):
```bash
python -m problem_extractor.full_eval --config <config yaml> --encoder <module:function> --model-name transreid \
  --work /home/Raid/Data/fe_work --steps recovery
```
The step prints `tracker_acc=.. reid_top1=.. corrected=.. harmed=.. net=.. n_scored=..` (both types, headline variant, no gate).

## Outputs (in `--out`)

- `report.md`: headline table per type (tracker accuracy, re-ID top-1 / top-3, mean rank of the first correct track, corrected, harmed, net,
  share of tracker errors fixed, share of correct assignments broken), correction tables (tracker status x re-ID top-1), per offset,
  per variant (start / mid / end / mean / max), threshold table, track-level queries, per set, per video, skipped problems.
- `per_query.csv` (one row per post-event crop and problem), `per_problem.csv` (one row per involved hypothesis: track-level query),
  `per_video.csv`, `per_set.csv`, `threshold.csv`, `metrics.json`, `config.yaml`.
- `plots/`: `corrections_by_type.png`, `top1_vs_offset.png`, `top1_by_variant.png`, `net_vs_threshold.png`, `per_video.png`.
- `sheets/<video>/<problem_id>.jpg` + `index.md` (same look as the lag sheets; parts `_p2` ... above 16 columns).

## Reading notes

- Tracker status of a query = its own hypothesis in the history gallery: `own_correct` (its identity equals the query's GT), `own_wrong`,
  `own_absent` (the hypothesis has no crop before T: a new track). CORRECTED = tracker wrong or absent and re-ID top-1 right; HARMED = tracker
  right and re-ID top-1 wrong. This is the argmax decision without a threshold; `net vs threshold` shows what a minimum score would change.
- A query is scored when its per-crop GT is not null and a correct track exists in the gallery; read n before any rate. A query counts once
  per problem; track identity = the majority GT of the sampled crops (purity on the sheets).
- The variants show which part of the history helps: `start` / `mid` / `end` use only that part, `mean` (headline) all sampled crops, `max`
  the best sampled crop.
- Sheets: rows = post-event crops (label `h=<hypo> GT=<gt> frame f (offset +k)`, tracker status, re-ID top-1, verdict), columns = history
  tracks (strip of s / m / e thumbnails, `h=`, `GT=` with purity, `INV`); green border = correct track, red = wrong, grey = no GT, `own` = the
  tracker's assignment, `top1` = the re-ID decision (bold red = wrong). The median own-track speed warning has the same meaning as in the
  temporal evaluation: above the gate speed the fps is probably wrong.
