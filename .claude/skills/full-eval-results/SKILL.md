---
name: full-eval-results
description: Find and read the results of the full-dataset evaluation (kit reports per video, model comparison, event report, temporal (lag) report, recovery report, CSVs, per-problem sheets) and interpret the numbers. Use when asked where the results are, how to read the report, what the metrics mean, or to look at the sheets or per-video reports.
---

# Full evaluation: where the results are and how to read them

`<work>` = the `--work` folder, `<m>` = `<model-name>__<preproc>` (e.g. `transreid__letterbox`).

```text
<work>/split/eval_split_v1.json                         which videos are validation / test
<work>/templates/<m>/{validation,test}/<video>.npz      embeddings (kit templates)
<work>/results/<m>/v1/per_video/<video>/report.md       kit report per video (test videos)
<work>/results/<m>/v1__all_methods/report.md            all methods for the model
<work>/results/comparison_v1/report.md                  models side by side
<work>/events/<m>/report.md                             swap/switch events: headline + tables
<work>/events/<m>/event_results.csv                     one row per query
<work>/temporal_problems/<m>/sheets/<video>/<problem>.jpg, index.md   query x gallery sheet per problem (see full-eval-temporal)
<work>/events/<m>/per_video.csv                         per video, with TOTAL rows per split set
<work>/events/<m>/metrics.json, config.yaml             numbers and the exact settings
<work>/events/<m>/sheets/<video>/index.md + <problem>.jpg
<work>/temporal/<m>/report.md                           lag table (lags 1..60), d-bin table, totals per set
<work>/temporal/<m>/per_lag.csv, per_dbin.csv, per_cell.csv, per_video.csv, metrics.json, plots/   see full-eval-temporal
<work>/temporal_problems/<m>/report.md, per_problem_lag.csv   problems-only mode: lag table per type (swap, switch), one row per query
<work>/recovery/<m>/report.md, per_query.csv, per_problem.csv, sheets/<video>/<problem>.jpg   post-event re-link: corrected / harmed vs the tracker (see full-eval-recovery); also gallery.csv, threshold_fused.csv, plots/lambda_sweep.png (pixel-distance variants dist / fused) and correctability/ (what re-ID can and cannot correct: correctability.csv, plots/, examples/*.jpg); the report starts with the accuracy-of-correction block, `problem_outcomes.csv` lists every problem with outcome, reason, sheet path, `plots/keypoints.png` + report section Keypoints; with `--recovery-direction history_query` the inverse (history = query), with `both` the subfolders `post_query/` and `history_query/` plus a comparison report.md
<out_dir>/track_set/videos/<video>/meta.json            every crop: label, keypoints, position, events
<out_dir>/problems/<video>/problems.json                the problem list
```

## Reading the numbers

- Kit: validation videos set the thresholds, test videos are reported; the per-video reports exist for the test videos only.
  Sites are one per video (the track set has no site information).
- Events: the headline is scope `minus_own`. Read `scored / queries` (and the skip reasons) before any rate: a query is
  scored only when the gallery holds a vehicle with the query's identity. Every rate shows its n. `all` is inflated by the
  tracker's own track at T; `others` is the old 5b scope. A gate that lowers top-1 relative to "none" removes correct
  matches; compare before trusting it.
- Temporal: read the `cross_track` table (the tracker's own continuation removed) and the n of every cell; small d and small lag
  are easy by physics, a cell with few positives says nothing (details in `full-eval-temporal`).
- Sheets: one image per problem; each row shows the query history, then the top candidates with cosine, label,
  positive/negative flag and gate status.
- A crop's `events` list in `meta.json` shows which problems it belongs to (`role` history / candidate, `offset` from T).

Quick checks:
```bash
python - <<'PY'
import json,glob
m=json.load(open(sorted(glob.glob("/home/Raid/Data/fe_out/track_set/videos/*/meta.json"))[0]))
print(m["n_crops"], m["n_tracks"], len(m["problems"]))
print([c["events"] for t in m["tracks"] for c in t["crops"] if c["events"]][:2])
PY
```

## Event check line

The event, temporal (problems-only) and recovery reports have a line `Check from the labels: events whose labels do not change at T: n (ids ...)`
(swap problems whose GT label does not change at T; they are still scored). The same counts are in `<out_dir>/track_set/summary.json` (`event_check`) and
printed by the `tracks` step. A swap sheet shows `T=<first new frame> (last old frame <a>)`; history and post-event identities differ for a swap.
`N swap problems have no event_check` = a track set from before `problems_version` 2: migrate (`full-eval-run`, "Old track set").
