---
name: full-eval-events
description: Run only the swap/switch event evaluation from existing kit templates, with other gate settings, another window, or without sheets. Use when asked to re-run, tune, or change the gates of the event evaluation, event_eval, or the swap/switch evaluation.
---

# Event evaluation alone

Needs a finished `full-eval-run` for the model (templates exist). Run from the repo root.

```bash
python -m problem_extractor.event_eval \
  --dataset /home/Raid/Data/fe_out/track_set \
  --templates /home/Raid/Data/fe_work/templates/transreid__letterbox \
  --out /home/Raid/Data/fe_work/events_gate2 \
  --gate-radius-px 150 --gate-road-m 5 --gate-road-speed-mps 40
```
`--out` must be a **new** folder (an existing `report.md` is refused). Options: `--window N` (default `window_frames` of
`meta.json`; 60 with a warning in the report if absent), `--topk 5`, `--no-sheets` (skip the images, faster).

## Definitions (docs/FULL_EVAL.md section 4)

- Query = history crops of each involved hypothesis with `T - window <= frame < T`. Gallery = crops at frame T.
- Three gallery scopes in every run: **`minus_own` (headline)**, `all` (includes the query's own track at T: inflated, the tracker's
  own continuation), `others` (not the involved hypotheses).
- Gates: `motion` = candidate centre within `--gate-radius-px` of the motion box; `road` = within
  `--gate-road-m + --gate-road-speed-mps * (T - last query frame) / fps` of the query's last road position. Both are untuned.
- Videos with problems but no template (not in the split) are listed and skipped.

Cautions: read the "scored / queries" line first; the query identity is a majority vote over the window while the gates start
from the last crop (a mixed window can lose its true match to a gate); the motion radius does not grow with the gap.
