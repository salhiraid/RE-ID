# Decision log

| Date | Decision | Reason | Decided by |
|---|---|---|---|
| 2026-12-11 | Phase 0 redefined around problem-track set (metadata + problem JSON, 3D-aware metrics, TPR@FPR 1%/5%, swaps corrected, per-track acceptance, format/color attributes). Phases 4-6 deferred. | User request | User |
| 2026-12-24 | Internal training set from our own videos, trained together with VeRi; all agents run on Opus; embedding at most 256. | User request | User |
| 2026-12-24 | PROPOSED: "same model and colour" groups are hard negatives (`gid`), never one identity (`pid`); training videos are held out of `full_eval`. | `docs/INTERNAL_DATASET.md` sections 1, 2 | waiting for the user |
