# Decision log

| Date | Decision | Reason | Decided by |
|---|---|---|---|
| 2026-12-11 | Phase 0 redefined around problem-track set (metadata + problem JSON, 3D-aware metrics, TPR@FPR 1%/5%, swaps corrected, per-track acceptance, format/color attributes). Phases 4-6 deferred. | User request | User |
| 2026-12-24 | Internal training set from our own videos, trained together with VeRi; all agents run on Opus; embedding at most 256. | User request | User |
| 2026-12-24 | PROPOSED: "same model and colour" groups are hard negatives (`gid`), never one identity (`pid`); training videos are held out of `full_eval`. | `docs/INTERNAL_DATASET.md` sections 1, 2 | waiting for the user |
| 2026-12-24 | `view_azimuth_deg` is measured from the line vehicle -> camera, signed (`dataset_generator` 0.2.0). Delta-azimuth results of sets built with 0.1.0 are not comparable. | The old angle did not change while a car drove past the camera | User |
| 2026-12-24 | Loose photos may be used for training: the ID is one number per physical vehicle with make, model and years as its name; generated views are allowed for training only. | User request | User |
| 2026-12-24 | PROPOSED: make + model + years + colour is never an identity by itself; a person confirms every "same" twice; validation holds models that training never sees. | `docs/IMAGE_DATASET.md` sections 1, 2, 4 | waiting for the user |
