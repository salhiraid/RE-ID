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
| `study-writer` | Haiku | Documents, reports, code, configs, experiment logs |
| `data-handler` | Haiku | Dataset inspection, conversion, splits, leakage checks |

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
Small re-ID students (OSNet, ResNet-18, MobileNetV3, EfficientNet-B0) with a 128 or 256-d embedding are distilled from the 2048-d FastReID VeRi-776 teacher (`distill/`, `configs/distill/`): `bash scripts/train_distill.sh configs/distill/osnet_x0_5_e128.yaml`, then `python -m distill.compare` for the table and `--encoder encoders.student:encode` for the full evaluation. Design, config keys and what is only verifiable on the GPU server: `docs/DISTILLATION.md`. Many runs unattended (GPU pool, 57-run OSNet-first sweep with a preflight of every config, `experiments/sweep/sweep_status.md`, `experiments/sweep/osnet_report.md`): `bash scripts/run_sweep.sh --dry-run`, then `docs/DISTILLATION.md` section 11.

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
( cd reid_eval_kit && python selftest.py --quick )
```
