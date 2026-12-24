# Vehicle Re-ID and Tracking Study

Goal: handle occlusion and lost tracks better in our vehicle tracker, and build a small, strong vehicle re-ID model trained on open datasets and evaluated on our internal tracking dataset.

## Start here
1. Read `docs/PLAN.md` — phases, gates, success criteria, inputs needed.
2. Start Claude Code from this folder so the agents in `.claude/agents/` are loaded:
   ```
   cd /home/raidcsal/workspace/vehicle-reid-study && claude
   ```
3. Work phase by phase. Each phase ends with a **GATE** you validate before the next phase starts.

## Agents
| Agent | Model | Use for |
|---|---|---|
| `study-planner` | Opus | Plans, design decisions, reviews, go/no-go |
| `study-analyst` | Opus | Failure analysis, metrics, ablations, result interpretation |
| `study-writer` | Opus | Documents, reports, code, configs, experiment logs |
| `data-handler` | Opus | Dataset inspection, conversion, splits, leakage checks |
| `dataset-builder` | Opus | Code that builds the car dataset from videos, annotations and calibration |
| `dataset-curator` | Opus | Builds and reviews the internal training set, corrects its labels |
| `reid-trainer` | Opus | Trains and compares the small students, ablations, model choice |

Typical loop: planner decides → writer/data-handler execute → analyst reviews → you validate the gate.

## Folder layout
```
docs/          PLAN.md (source of truth), DECISIONS.md (decision log)
.claude/agents/ sub-agent definitions
configs/       experiment configs (YAML)
src/           training, evaluation, tracker code
scripts/       dataset and utility scripts
data/          raw/ and processed/ datasets — NOT versioned (may be licensed or internal)
experiments/   one folder per run + LOG.md
reports/       phase reports
```

## Encoders
OSNet, TransReID, CLIP-ReID and FastReID (SBS R50-ibn, VeRi-776) are used with `--encoder encoders.<name>:encode`; setup, download script and the no-internet route are in `docs/ENCODERS.md`.

## Distillation
Small re-ID students (OSNet, ResNet-18, MobileNetV3, EfficientNet-B0) with a 128 or 256-d embedding are distilled from the 2048-d FastReID VeRi-776 teacher (`distill/`, `configs/distill/`): `bash scripts/train_distill.sh configs/distill/osnet_x0_5_e128.yaml`, then `python -m distill.compare` for the table and `--encoder encoders.student:encode` for the full evaluation. Design, config keys and what is only verifiable on the GPU server: `docs/DISTILLATION.md`.

## Internal training set
`python -m internal_dataset build` turns our annotated videos, or plain vehicle images, into a small multi-view re-ID set (vehicle, view angle, colour, type, look-alike groups, review sheets); `configs/distill/internal/` trains 128 / 256-d OSNet students on VeRi plus this set, with look-alikes in every batch. Videos used for training must be kept out of the evaluation with `full_eval --holdout-videos`. Findings, design, commands and what is still unverified: `docs/INTERNAL_DATASET.md`.
Loose photos without video: names (make, model, years, colour) from a local vision-language model, question pages on which a person confirms the same vehicle, generated extra views with a check: `docs/IMAGE_DATASET.md`.

## Swap events
The swaps file lists two entries per swap (last frame with the old GT label, first frame with the new one); a swap problem is one pair, T = the first new frame (`problems_version` 2). A track set built before that is migrated without new crops or templates: `docs/FULL_EVAL.md` section 3.3.

## Notes
- Datasets are not stored in version control. Check licences before use (some vehicle re-ID sets are non-commercial).
- No NVIDIA GPU was detected in the current environment; training needs a GPU machine.

## Version control and progress tracking
- The folder is a git repository. Commit at every gate, with the phase in the message (e.g. `phase0: gate 0 validated`).
- `docs/STATUS.md` always shows the current phase, the current gate, and what is blocking. Agents read it first and update it when a gate changes.
- `docs/DECISIONS.md` is the decision log; update it with each decision.
- Data and model weights are git-ignored and never committed.

## Server setup
```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s dataset_generator/tests -t .
python -m unittest discover -s problem_extractor/tests -t .
python -m unittest discover -s internal_dataset/tests -t .
( cd reid_eval_kit && python selftest.py --quick )
```
