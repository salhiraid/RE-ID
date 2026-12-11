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
