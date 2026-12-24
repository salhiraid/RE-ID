# Vehicle Re-ID + Tracking Improvement — Study Plan

**Status:** DRAFT v0.2 — Phase 0 redefined around the problem-track dataset. Waiting for sample files and Phase 0 inputs.
**Working rule:** each phase ends with a **GATE**. We do not start the next phase until you validate the gate.
**Priority:** Phases 0–3 (re-ID model and its evaluation) are active. Phases 4–6 (tracker integration, tracker-level evaluation, productization) are **DEFERRED** until the model is validated.

## 0. Goals

1. **Tracking problems:** handle occlusion, lost tracks (re-appearance after a gap) and ID switches better, using re-ID where it helps.
2. **Re-ID model:** a small, state-of-the-art vehicle embedding model, trained on open datasets, evaluated on our internal problem-track data, deployable in the product.
3. **Vehicle attributes:** the vehicle **format** (body type / shape) and **color** are first-class signals, used both in the model and in the matching logic.

## 1. Data we receive

Per **problem track** (a track where our tracker made a mistake):
- All crops of all frames of the track, with their image paths.
- The annotations for those crops.
- **Metadata file (JSON):** ground truths, predictions, 3D distance of each crop to our annotations, calibration, and other information.
- **Problem file (JSON):** the problem bounding boxes, the predicted track IDs, and the ground-truth track ID.

Schemas are not yet known. **The loader is written only after we review sample files** (see Phase 0 inputs). No code will assume field names before that.

## 2. Metrics

All metrics are computed on the problem-track set and on the internal re-ID benchmark built from it. Ground truth always comes from the metadata/annotations, never from the tracker output.

### 2.1 Swap correction (tracking impact)
- **Swaps corrected by re-ID:** for each problem track, the number of ID switches / wrong assignments that re-ID would fix (crop assigned to the correct GT track instead of the wrong predicted track). Reported as total and per problem track.
- **Corrected by cause:** same count split by problem cause (see Phase 1 taxonomy).

### 2.2 Per-track matching (re-ID quality)
- **Crop acceptance rate per track:** for a track, the fraction of its crops that the re-ID accepts as matching the track's reference gallery at the operating threshold. Reported per track, then averaged.
- **3D-aware matching accuracy per track:** for every crop of the track, the model matches it to the track; the match is counted correct only if the matched vehicle is the GT vehicle **and** its 3D distance (from metadata, using calibration) is within threshold τ. Reported at several τ (proposed: 0.5 m, 1 m, 2 m — to be confirmed).
  - *Interpretation to confirm:* "respecting the 3D distance" = correct match requires 3D proximity as well as identity. Tell us if you meant something else.

### 2.3 Verification and retrieval ratios (re-ID model)
- **TPR at FPR = 1%** and **TPR at FPR = 5%** (and 0.1% if the data allows).
- **Number of false positives (FP count)** at the operating thresholds that correspond to those FPR values, and FP per track / per hour.
- **Rank-1, mAP** for completeness only (Rank-1 is not the decision metric).
- **3D-aware versions** of the above, using the same 3D rule as 2.2.

### 2.4 Attribute metrics
- **Format (body type) accuracy** and **color accuracy**, per attribute class, plus confusion matrices.
- **Track-level attribute vote accuracy:** majority vote over the track's crops vs the GT attribute.

### 2.6 Difficulty bins (evaluation protocol, from eval.png)
- Every crop pair is labelled same-object / different-object and described on four axes: **Δ position** (3D distance), **Δ azimuth** (viewpoint angle difference), **occlusion**, and **keypoints**.
- Metrics (TPR at FPR, FP counts, acceptance rate) are reported per bin on each axis and per test video, then pooled and averaged over all videos with confidence intervals.
- Validation videos fix the decision threshold once; test videos use that threshold.
- Keypoints need a source (open question, see `docs/DATASET_PIPELINE.md` section 8).

### 2.5 Efficiency
- Params, FLOPs, embedding dimension, latency per crop on target hardware (once known).

## 3. Phases and gates

### Phase 0 — Intake and baseline (no model training)
1. Review sample files (metadata, problem JSON, calibration, crop folder layout). Define the schema with you.
2. Inventory the problem-track set: number of problem tracks, crops per track, cameras, day/night share, problem-cause counts if already tagged, 3D distance distribution.
3. Inventory the current tracker: algorithm, motion model, association cost, track states, lost-track buffer, any appearance cue used today.
4. **Baseline numbers:**
   - Current tracker on the problem set: number of swaps, lost-track count, fragmentation, IDF1/HOTA if the annotated tracking dataset is available.
   - **Off-the-shelf pretrained re-ID models** (small and large) on the problem set, using all metrics in section 2. This gives the starting point the new model must beat.
   - Oracle upper bound: how many swaps are correctable at all with perfect appearance matching.
5. Check licenses of the open datasets (Phase 2). Commercial use matters: some vehicle re-ID datasets are non-commercial only.

**GATE 0 — you validate:** schemas, metric definitions (especially the 3D rule and the τ values), baseline numbers, success criteria, target hardware and latency budget, license decisions.

### Phase 1 — Failure analysis
- Tag every problem track with a cause: `occlusion-full`, `occlusion-partial`, `detector-miss`, `camera-exit-reentry`, `similar-looking-vehicle`, `small-or-far`, `night`, `motion-model-failure`, `other`. If the problem JSON already has causes, use them.
- Count swaps and lost tracks per cause. Decide which causes appearance (re-ID) can fix.
- Report: `reports/phase1_failure_analysis.md`.

**GATE 1 — you validate:** cause distribution and which causes the re-ID model should target.

### Phase 2 — Datasets and internal benchmark
- **Car dataset creation** from the remote repository (videos / annotations / calibration): see `docs/DATASET_PIPELINE.md`, built by the `dataset-builder` agent.
Open dataset candidates (verify license first):
- **VeRi-776**, **VehicleID**, **VERI-Wild**, **CityFlow-ReID / AI City Challenge** (vehicle re-ID, with multi-camera data)
- **VRIC**, **VehicleX / synthetic** (optional, for domain gap)
- **Market-1501 / MSMT17** (person re-ID, optional, for ablation of the training recipe only)
- **Attribute labels:** check whether VeRi-776 / VehicleID / VERI-Wild provide color and type labels. If not, we need an attribute-labeled source (see section 4). VeRi-776 does (`colorID`, `typeID` in `train_label.xml`), see `docs/INTERNAL_DATASET.md` section 3.

Work:
- Unified loader: `image_path`, `pid`, `camid`, `vehicle_format`, `color`, `frame`, `bbox`, `split`.
- Duplicate and leakage checks between train and test identities.
- **Internal benchmark** from the problem-track set: query/gallery split by camera and time, strictly separate from training. Occlusion and lost-track crops are kept as a tagged subset.
- Optional: internal training data from non-problem tracks (pseudo-labels from high-confidence, non-occluded segments), kept separate from the benchmark.

**GATE 2 — you validate:** dataset list after license check, attribute label sources, benchmark protocol and split.

### Phase 3 — Model: size sweep, attributes, distillation
*Status: the distillation framework (3.2 students, 3.3 FastReID VeRi teacher -> student with a 128 / 256-d embedding, 3.5 losses, ONNX inspection) is implemented and CPU-tested (`distill/`, `docs/DISTILLATION.md`); no real VeRi training run yet; 3.1 size sweep and 3.4 attributes not started.*

**3.1 Input template size sweep.** Train and evaluate at input sizes 32, 64, 128, 256 (max 256), with aspect ratio kept or fixed (e.g., 256×128 vs 128×64). Report accuracy vs latency vs params for each size. Expect 32–64 px to be the on-device sweet spot if accuracy holds; the sweep will tell us.

**3.2 Small backbones (students).** OSNet-x0.25 / x0.5, MobileNetV3-Small/Large, EfficientNet-B0, ResNet-18 (pruned), MobileViT-XS / ViT-Tiny. Keep params ≤ 5M (proposed).

**3.3 Teacher–student distillation.** A large teacher (not shipped) — a strong ViT or CLIP-based ReID model — distilled into the small student via:
- feature distillation (embedding matching, cosine loss),
- logit/soft-label distillation for identity and attributes,
- optional relation distillation (pairwise similarity structure).

**3.4 Attribute-aware model (proposed innovation).**
- Multi-task heads: identity embedding + **vehicle format** + **color**, sharing the backbone.
- Attribute losses: cross-entropy with label smoothing; color augmentations (day/night color constancy, illumination jitter) so color stays reliable at night.
- Output: the embedding plus per-crop attribute probabilities.
- **Use in matching:** attribute gating — reject a candidate when format or color confidently disagrees with the track's attribute vote. Evaluated as an ablation (with vs without gating).

**3.5 Losses and augmentation.** ID loss (label smoothing), batch-hard triplet, optional circle/center loss. Random erasing and synthetic occlusion (for our occlusion problem), color jitter, random grayscale.

**3.6 Post-training.** INT8 quantization, ONNX export. TensorRT only if the target supports it.

Each experiment: `configs/<id>.yaml`, results in `experiments/<id>/`, one line in `experiments/LOG.md`.

**GATE 3 — you validate:** the chosen input size, backbone, teacher, attribute design, and the results table against the Phase 0 baseline on the internal benchmark (all metrics in section 2).

### Phase 4 — Tracker integration — DEFERRED
Planned design, to be reviewed after GATE 3:
1. Keep the current motion model; add an occlusion-aware Kalman filter if missing.
2. Appearance-aware association: motion gate + appearance cost (per-track EMA gallery) + attribute gate.
3. Lost-track buffer with re-ID and spatial re-activation.
4. Selective re-ID: embeddings only for new, low-confidence, or lost-track detections.
5. Gallery update only from high-confidence, non-occluded crops.

### Phase 5 — Tracker-level evaluation — DEFERRED
Full tracker evaluation (IDF1, HOTA, ID switches, fragmentation, latency) and ablation, against the Phase 0 baseline. Model-level evaluation stays in Phase 3.

### Phase 6 — Productization — DEFERRED
Export and latency benchmark on target hardware, integration API, regression tests, monitoring plan.

## 4. Agent system (who does what)

| Agent | Model | Role |
|---|---|---|
| `study-planner` | Opus | Plans phases, reviews plans, designs experiments, go/no-go |
| `study-analyst` | Opus | Failure analysis, metric interpretation, ablations |
| `study-writer` | Opus | Documents, code, configs, experiment logs from approved specs |
| `data-handler` | Opus | Dataset loading, conversion, statistics, splits, leakage checks |
| `dataset-builder` | Opus | Code that builds the car dataset (`docs/DATASET_PIPELINE.md`) |
| `dataset-curator` | Opus | Internal training set: build, review, label corrections (`docs/INTERNAL_DATASET.md`) |
| `reid-trainer` | Opus | Student training with internal data, ablations, model choice |

Flow: `study-planner` decides → `study-writer` / `data-handler` execute → `study-analyst` analyses → **you validate at the gate** → next phase.

## 5. Inputs needed from you

**Before GATE 0 (Phase 0):**
1. **Sample files:** one example each of the metadata JSON, the problem JSON, the calibration file, and the crop folder layout. Schemas are defined from these.
2. **Confirm interpretations:** the 3D-aware matching rule and the τ values in section 2.2; the vehicle format categories and color classes.
3. **Target hardware** for inference and the **latency/memory budget** per crop.
4. **Camera setup:** resolution, fps, number of cameras, viewpoints, day/night share, typical vehicle size in pixels.
5. **Current tracker:** name or code location, detector, lost-track buffer settings.
6. **Licensing:** is the product commercial; are non-commercial datasets acceptable for pretraining only?
7. **Compute:** GPU for training? (No NVIDIA GPU was detected in the current environment.)

## 6. Risks

- Open datasets have a domain gap with our cameras → internal problem-set benchmark and fine-tuning.
- Color is unreliable at night and under strong illumination → color-constancy augmentation; attribute confidence gating.
- Very small templates (32 px) may lose identity detail → the size sweep decides; larger size only if the accuracy gain justifies latency.
- Small problem-track set → statistical noise in TPR at 1% FPR; report confidence intervals (bootstrap over tracks).
- Non-commercial dataset licenses → checked in Phase 2 before training.
