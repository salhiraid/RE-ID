---
name: full-eval-recovery
description: Run only the recovery (post-event re-link) evaluation from existing kit templates: after a swap or switch at frame T, match the crops of the next 10 frames against the history of the tracks before T (gallery sampled from the start / mid / end of each history) and count how many tracker errors re-ID corrects and how many correct assignments it breaks. Use when asked to re-run, tune, or read the recovery evaluation, recovery_eval, the corrected / harmed numbers, or the recovery sheets.
---

# Recovery (post-event re-link) evaluation alone

Needs a finished `full-eval-run` for the model (templates exist). Run from the repo root. Contract: `docs/FULL_EVAL.md` section 4c.

Question: after a swap or switch at T, can re-ID put the post-event crops back on the right history track, and what does that change
compared with the tracker's own assignment? Queries = the crops of frames T..T+9 (`--post-frames`, `--post-offset`) of the involved
hypotheses (`--post-queries all`: every hypothesis); gallery = every hypothesis with a crop in T-60..T-1 (`--history-window`), each
represented by 2 crops (`--per-part`) from each of 3 contiguous parts (`--parts`: start / mid / end) of its history. Besides the cosine
matching there are the pixel-distance variants `dist` (nearest last box) and `fused(lambda)` (cosine - lambda * d_px / 100 px), with lambda
chosen on the validation videos, and a correctability analysis of what re-ID can and cannot correct.

```bash
python -m problem_extractor.recovery_eval \
  --dataset /home/Raid/Data/fe_out/track_set \
  --templates /home/Raid/Data/fe_work/templates/transreid__letterbox \
  --out /home/Raid/Data/fe_work/recovery_manual \
  --videos-dir <videos_dir from the config> --annotation-dir <annotation_dir from the config>
```
Other options: `--post-frames 10 --post-offset 0 --history-window 60 --parts 3 --per-part 2 --post-queries involved|all`,
`--gate-m 3 --gate-speed-mps 40` (road-distance gate in metres, diagnostic), `--lambdas 0 0.25 0.5 1 2 4 8 --dist-scale-px 100 --no-distance-factor`,
`--no-correctability`, `--direction post_query|history_query|both`, `--sheet-queries 6 --no-sheets --max-sheets N --no-plots`.
If no sheet is written, the report and stdout say `no sheets written, reason: ...` (`--no-sheets`, write errors, cap, nothing to draw); without pandas `correctability/` is skipped with a note in the report.
`--out` must be a **new** folder. Through `full_eval` (writes to `<work>/recovery/<model>__<preproc>/`, skip marker `report.md`; videos and
annotations come from the config, the gate from `--gate-road-m` / `--gate-road-speed-mps`; options `--recovery-post-frames`,
`--recovery-history-window`, `--recovery-parts`, `--recovery-per-part`, `--recovery-queries`, `--recovery-no-sheets`, `--recovery-max-sheets`,
`--recovery-lambdas`, `--recovery-dist-scale-px`, `--recovery-no-distance-factor`, `--recovery-no-correctability`, `--recovery-direction`, all part of its rerun check; a folder without `direction` in its config counts as `post_query`):
```bash
python -m problem_extractor.full_eval --config <config yaml> --encoder <module:function> --model-name transreid \
  --work /home/Raid/Data/fe_work --steps recovery
```
The step prints first the accuracy-of-correction block (problems, fully / partly / not corrected, harmed, no tracker error, no candidate, upper bound, achieved; all videos, test videos, per type, fused on test), then `tracker_acc=.. tracker_acc_linked=.. own_correct/wrong/absent=.. reid_top1=.. corrected=.. harmed=.. false_link=.. net=.. n_scored=..`
(both types, headline variant, no gate), a line `lambda*=.. fused, test videos: top1=.. corrected=.. harmed=.. net=..; all videos, in-sample for lambda*: ...` (the test numbers are the honest ones) and a line
`outcomes (reid): corrected=.. harmed=.. not_corrected=.. no_candidate=.. both_right=..`.

Directions (`docs/FULL_EVAL.md` 4d): `post_query` (default) = post-event crops are the queries, history the gallery; `history_query` = the inverse: the history tracks of the involved
hypotheses are the queries (start / mid / end sampled crops), the post-event tracks (all their crops, shown in thirds) the gallery, `mean` = mean pairwise cosine, pixel distance = last query crop
-> FIRST candidate crop, no per-offset tables; `both` = subfolders `post_query/` and `history_query/` (each complete) + top-level `report.md` with a comparison table, `config.yaml`, `metrics.json`.
Keypoints (both directions, diagnostic only, not in any score): `kp_rate` = shared visible / union visible keypoints, per-crop `n_vis`; columns `n_vis_*` / `kp_rate_*` in `per_query.csv`, `n_vis_mean` /
`n_vis_parts` in `gallery.csv`; sheet cells `kp 9/14 (64%)` and `nvis <n>` under every thumbnail; report section "Keypoints" and `plots/keypoints.png`.

The correctability analysis alone, on a finished recovery folder:
```bash
python -m problem_extractor.correctability --recovery-out /home/Raid/Data/fe_work/recovery/transreid__letterbox \
  --dataset /home/Raid/Data/fe_out/track_set --fused-variant fused1
```

## Outputs (in `--out`)

- `report.md`: starts with the block **Accuracy of the correction** (problems, fully / partly / not corrected, harmed, no tracker error, no candidate, upper bound, achieved, per type, test vs all videos (in-sample for lambda*), and the problem list with reason and sheet link); then the headline table per type (own correct / own wrong (wrong link) / own absent (no link), tracker accuracy among linked tracks and
  overall, re-ID top-1 / top-3, mean rank of the first correct track, corrected, harmed, net, share of tracker errors fixed, share of correct
  assignments broken; `all` and `clean` rows), correction tables (tracker status x re-ID top-1), per offset, per variant (start / mid / end / mean /
  max / dist / fused), the sections "Distance factor" (matching variants reid | dist | fused(lambda*) on validation, test and all videos,
  the lambda sweep, per offset and per video, the fused threshold table), threshold table (with `false_link`), track-level queries, per set,
  per video, skipped problems, and "What can be corrected" (outcome classes, problem outcomes with the upper bound, corrected rate by factor).
- `per_query.csv` (one row per post-event crop and problem; variants, d_px, gap and the factor columns), `per_problem.csv` (one row per involved
  hypothesis: track-level query), `gallery.csv` (identity, purity, mixed, first / last frame, window crops per part, sampled frames per history track; per_query.csv has the same history columns
  for the top-1, the correct and the own track), `per_video.csv`, `per_set.csv`, `threshold.csv`,
  `threshold_fused.csv`, `problem_outcomes.csv` (one row per problem and variant: outcome, reason, sheet path), `metrics.json`, `config.yaml`.
- `plots/`: `corrections_by_type.png`, `top1_vs_offset.png`, `top1_by_variant.png`, `net_vs_threshold.png`, `net_vs_threshold_fused.png`,
  `lambda_sweep.png`, `per_video.png`, `keypoints.png`.
- `correctability/`: `correctability.csv`, `problem_outcomes.csv`, `plots/` (outcomes by type / video, problem outcomes with the upper bound, corrected
  rate by factor, margin against distance, rank of the correct track, status x outcome, outcomes by variant; suffix `_reid` / `_fused`) and
  `examples/{corrected,uncorrected_wrong_rank,no_candidate,harmed}.jpg` (`examples/fused/` for the fused variant).
- `sheets/<video>/<problem_id>.jpg` + `index.md` (same look as the lag sheets; parts `_p2` ... above 16 columns).

## Reading notes

- Tracker status of a query = its own hypothesis in the history gallery: `own_correct` (its identity equals the query's GT), `own_wrong`
  (wrong link), `own_absent` (the hypothesis has no crop in the history window [T-60, T-1]: a new track, fragmentation / no link). The queries come only
  from swap / switch problems (error events): the tracker rates are not rates on the tracker's whole output. CORRECTED = tracker wrong or absent and re-ID top-1 right; HARMED = tracker
  right and re-ID top-1 wrong. This is the argmax decision without a threshold; `net vs threshold` shows what a minimum score would change; the net
  pays no cost for linking a vehicle that is really new, `net with false links` does (`false_link` = unscored `own_absent` queries above the threshold).
- A query is scored when its per-crop GT is not null and a correct track exists in the gallery; read n before any rate. A query counts once
  per problem; track identity = the majority GT of ALL crops of the track in the history window (the sampled crops give the scores only; purity on the
  sheets; a track with purity < 60 % or a tie is `mixed`, the `clean` rows leave out the queries whose correct track is mixed).
- `dist` ranks by the smallest pixel distance to the last box of each track, `fused<lambda>` = cosine - lambda * d_px / 100 (lambda = 0 is the cosine
  variant); lambda* is chosen on the validation videos and applied to the test videos, the all-videos numbers are in-sample.
- `correctability/`: `corrected`, `not corrected: wrong rank`, `harmed`, `both right`, `no candidate` (`gt missing`, `identity not in history`,
  `identity only a minority in a track`); problem outcomes `fully / partly / not correctable`, `harmed` (no tracker error, but re-ID breaks a correct assignment), `no tracker error`, `no candidate` (inverse adds `identity not in post-event crops`); upper bound = share of
  problems whose correct track is in the gallery; a factor bin with fewer than 10 tracker errors has no rate.
- The variants show which part of the history helps: `start` / `mid` / `end` use only that part, `mean` (headline) all sampled crops, `max`
  the best sampled crop.
- Sheets: rows = post-event crops (label `h=<hypo> GT=<gt> frame f (offset +k)`, tracker status, re-ID top-1, verdict), columns = history
  tracks (strip of s / m / e thumbnails with `GT=` and `s f<frame>` under each, `h=`, `GT=` with purity, `n=<window crops> sampled <k>`, `s11 m12 e11` window
  crops per part, `f<first>-f<last>` history frames, `INV`, `mixed`); cell text `d=<px>px` = pixel distance and `gap <k>f` = frames since the track's last crop, mark `f` = fused
  top-1, row text `fused: correct|wrong -> CORRECTED|HARMED|same`; green border = correct track, red = wrong, grey = no GT, `own` = the
  tracker's assignment, `top1` = the re-ID decision (bold red = wrong). The median own-track speed warning has the same meaning as in the
  temporal evaluation: above the gate speed the fps is probably wrong.
- `history_query` sheets: rows = history tracks of the involved hypotheses (thumbnail = last history crop), columns = post-event tracks (first crop of each third, `n=<post crops>`); `n_vis` and `kp` text as above. A vanished vehicle (own absent, identity not in the post-event crops) has no candidate; a `false_link` is a link to a wrong candidate.
- If no sheet is written, the report and stdout say `no sheets written, reason: ...` in every direction (`--direction both`: one labelled line per direction on stdout).

## After the swap fix (`problems_version` 2): old outputs are wrong

A swap's T is now the first frame with the new label (the swaps file has two entries per event, last old frame and first new frame). An
recovery output made on a track set from before that has swap problems at the wrong frame (half of them without a label change). The report line
`Check from the labels: events whose labels do not change at T: n (ids ...)` names them; `N swap problems have no event_check` means the track set is old.
Migrate without new crops or templates (sequence in `full-eval-run`, "Old track set"): regenerate the problems (`python -m problem_extractor --config <yaml> --dry_run`),
`python -m problem_extractor.track_dataset --config <yaml> --refresh-events`, then delete `<work>/recovery/<model>__<preproc>` and rerun the step (full_eval stops with `track set changed since this report: delete <dir> and rerun` while an old report is there)
(`python -m problem_extractor.full_eval ... --steps recovery`, or this script with a new `--out`). The templates are not recomputed.
