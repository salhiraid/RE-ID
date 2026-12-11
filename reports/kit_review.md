# Review of `reid_eval_kit` (evaluation kit quality and fit to the study)

Reviewer: study-analyst. Date: 2026-12-11. Scope: everything under `reid_eval_kit/` (read-only; no file in the kit was changed).
Reference: `docs/PLAN.md` sections 2.2, 2.3 and 2.6.

**How this review was done.** I read every Python module, config and doc in the kit. I ran these checks myself, using scripts in `/tmp/kr/scripts`, working copies in `/tmp/kr`, and the project `.venv`:

- `selftest.py --quick` (passes, 1 min 41 s on CPU).
- A brute-force re-computation of the test metrics of `model_b__letterbox` from the raw templates (numpy, all within-video pairs).
- A check of how accurate the histogram-based AUC and EER are, on simulated score distributions.
- Edge cases: no calibration, no `site` field, a crop that is not 224x224, a missing crop file, misaligned templates, azimuth wrap-around.
- A CPU throughput and memory measurement of `accumulate_video`.

Each finding below is marked **[ran]** if I checked it by running code, or **[read]** if I checked it only by reading the code.

Severity levels used in the table:
- **important**: gives wrong numbers or a wrong claim, or blocks our goal.
- **pre_existing**: a design limitation or risk that does not break the current synthetic run but will matter on our data.
- **nit**: small, but worth fixing because it hides or could hide a problem.

---

## 1. Summary

| area | score (1-5) | one-line reasoning |
|---|---|---|
| Metric correctness | **4** | TAR, FAR, object-balanced TAR and FP counts at every threshold match a brute-force recount exactly **[ran]**. The headline AUC and EER come from 200-bin histograms, although the docs say 2,000-bin. The bootstrap ignores clustering by site. |
| Leakage | **4** | Thresholds and preprocessing mode are chosen on validation only. Oracles are labelled. The split tries to be site-disjoint. But the fallback to a non-disjoint split shows up only as a stderr warning, and `thr-global-oracle` runs by default even though the README says oracles are opt-in. |
| Join and template strictness | **4** | The `crop_uid` join is exact, and missing, extra or reordered rows fail loudly **[ran]**. The error message mislabels reorders and duplicates. `frame` is never checked. |
| Fit to our goal | **2** | The verification and difficulty-bin protocol (PLAN 2.6) is well covered. But PLAN 2.2 3D-aware matching, per-track acceptance at 1 %/5 %, FP counts per track or per hour, and GT-identity labels are missing. Missing occlusion data is silently counted as "visible". Evaluation needs every crop JPEG on disk, at 224x224. |
| Code quality | **3** | The core accumulator is solid and memory-bounded. But there are 4 parallel registries of variants, two ~120-line near-copies (`run_threshold_modes` and `run_site_gallery`), dead code, and a selftest that checks only that files exist. |
| Docs vs code | **3** | Several claims are wrong: "without calibration everything works", "`n_crops` required", the canonical sort key, "oracles are opt-in", "global AUC from 2,000 bins". |

Main points:
- **Measured facts.** The exact-count metrics are correct. The headline AUC is off by 2.5e-4 on the selftest data, and by up to 1.3e-3 AUC / 4e-3 EER on near-ceiling score distributions. The kit needs the full image dataset on disk even when you evaluate from templates only.
- **Interpretation.** The kit is a good engine for PLAN 2.3 and 2.6 (TPR@FPR per difficulty bin, validation threshold, bootstrap over videos). It is not yet a tool for PLAN 2.2 (per-track, 3D-aware matching), and it must be fed **GT track IDs** as `tracklet_id`, not tracker IDs.

---

## 2. Findings ranked by severity

| # | sev | file:line | what is wrong | failure scenario | suggested fix | how checked |
|---|---|---|---|---|---|---|
| 1 | important | `reid_data/loader.py:121-123,141`; `reid_eval/accumulate.py:235`; `reid_eval/bins.py:73-81,128` | Occlusion has **no "unknown" state**. If `occluded_annot` and `overlap_by_closer_box` are missing, the crop counts as *visible*. Position, azimuth and keypoints do have an unknown bin; occlusion does not. | On our data, if occlusion is not annotated, every pair lands in `both_visible`, and the occlusion axis claims "no degradation under occlusion". DATASET_FORMAT.md:15-16 says missing data gives "unknown". | Make `occluded` an Optional[bool] and add a 4th "unknown" occlusion bin (the cell shape then becomes `(P+1, A+1, 4, K+1)`). | [read] |
| 2 | important | `reid_eval/evaluation.py:139,360,501` → `reid_data/loader.py:116-117,177-183` | Evaluation calls the loader with `check_files=True`. **Every crop JPEG must exist**, and 100 sampled crops must be exactly 224x224x3, even though the evaluation only reads embeddings. | You compute templates on another machine and evaluate with meta.json only: `FileNotFoundError` on the first missing JPEG **[ran]**. Our problem-track crops are of arbitrary size: `ValueError expected 224x224x3` **[ran]**. This contradicts "only the saved templates" (README:5). | Pass `check_files=False, sample_images=0` in the evaluation entry points. Open images lazily, only for match and failure sheets. Move the 224 check to `export_templates` and `unpad_stretch`. | [ran] |
| 3 | important | `reid_data/loader.py:109,138`; `reid_eval/accumulate.py:227` | Labels are `tracklet_id` only. `identity_id` and `distance_m` are loaded but **never used** (grep). Positive = same tracklet; negative = different tracklet in the same video. | If tracker track IDs are given as `tracklet_id`, the two fragments of one GT vehicle after a lost track count as *negatives*, and an ID switch merges two vehicles into one *positive* set. That is exactly our problem-track case. The 3D-aware rule of PLAN 2.2 ("correct only if same GT vehicle **and** 3D distance ≤ τ") does not exist. | The data converter must write the GT track ID as `tracklet_id`. Use `identity_id` for positives when present (same identity = positive). Add the PLAN 2.2 metric as a separate module (see section 3). | [read] |
| 4 | important | `reid_eval/split.py:13,48-49`; `make_split.py:25,34-51`; DATASET_FORMAT.md:15-16 | `require_calibration=True` by default, so a dataset without `calibration.available` has **0 eligible videos**. `make_split` then **writes an empty split** and exits 0, with only warnings. | DATASET_FORMAT says "without calibration ... everything else works". In practice you get a split with `validation: []` and `test: []` **[ran]**, and the failure surfaces later as "no negative pairs". | Exit non-zero when validation or test is empty. Document `--no-require-calibration`, or default it to off. | [ran] |
| 5 | important | `reid_eval/metrics.py:7-9`; `reid_eval/aggregate.py:184,264`; `reid_eval/bins.py:12` | The headline, per-video, per-site and model-comparison **AUC and EER come from the 200-bin per-cell histograms**. The module docstring says the 2,000-bin histogram is used for the global AUC. | Selftest model_b: headline AUC 0.829333; 2,000-bin 0.829598; exact (Mann-Whitney with ties) 0.829586 **[ran]**. Simulated near-ceiling scores (pos ~N(.97,.01), neg ~N(.90,.03)): 200-bin AUC error 1.3e-3, EER error 3.8e-3 (about 10 % relative); 2,000-bin errors are below 1e-4 **[ran]**. Rankings of strong, similar models can flip. | Compute the global, per-video and per-site AUC and EER from `fine` (2,000 bins; already stored per video). Keep 200 bins for the cells only. Fix the docstring. | [ran] |
| 6 | important | `reid_eval/universal.py:20`; README.md:26,29 | `thr-global-oracle` is in `DEFAULT_VARIANTS`. README:29 says `*-oracle` variants are opt-in. | The default comparison report places an oracle (test-tuned) global threshold next to the honest ones. It is labelled ORACLE in the reports, but whoever copies `models_summary.csv` gets oracle rows by default. | Remove it from the defaults, or fix the README. Add an `oracle` column in every CSV, not only in `summary_csv`. | [read] |
| 7 | important | `reid_eval/all_methods.py:59-67,110-126`; `reid_eval/evaluation.py:384-386,399-401` | Methods are compared on **different subsets**: `thr-video` skips videos with fewer than 4 objects, and `thr-site` skips sites with a single test video. Also, `site_mean` uses the gated `site_averaged` value (sites with ≥30 pos and ≥30 neg pairs), while `site_std` uses all rows of `per_site.csv`. | On real data, the "TAR @ 1 %" of thr-site and of global are averages over different sites, and the "±" does not belong to the mean it is printed with. | Report every method on the intersection of evaluated units, or add an "n units" column and a warning. Compute the std over the same gated set. | [read] |
| 8 | pre_existing | `reid_eval/aggregate.py:136-142`; `reid_eval/compare.py:179` | The bootstrap resamples **videos independently**, but videos of one site share camera, background and traffic. | With site-disjoint validation and few test sites (selftest: 3 sites, 14 videos), the CIs and paired-difference CIs are too narrow, so "CI excludes 0" is over-claimed. | Cluster bootstrap: resample sites, then videos within sites. Or at least report the site-level CI next to the video-level one. | [read] |
| 9 | pre_existing | `reid_eval/split.py:81-84`; reports (no `site_disjoint` in `report.py`, `evaluation.py` or `model_compare.py`) | If whole sites cannot fill `n_val` within a 1.5x cap, the split falls back to a **random, non-site-disjoint** validation set. This is only a stderr warning, and the reports never say it. Unknown sites become one pseudo-site `"?"` (`split.py:103`). | The threshold gets tuned on cameras that also appear in test, and nothing in `report.md` says so. With no `site` field: `site_disjoint=False`, sites `['?']` **[ran]**. | Prefer a site-disjoint validation set with fewer videos (or fail unless `--allow-non-disjoint`). Copy `site_disjoint` and the split warnings into every `summary.json` and `report.md`. | [ran] |
| 10 | pre_existing | `reid_eval/model_compare.py:27-33,165-176` | `find_model_dirs` picks up **every** results folder of the same split *version* name. `split_sha256` and `bins_sha256` are checked only inside the paired bootstrap (`compare.py:156,168`). | A stale `results/oldmodel__x/v1` made with an earlier split file named `v1`, or with other bins, is silently ranked in the comparison tables. | Check `split_sha256` and `bins_sha256` from each `thresholds.json` against the first model, and fail or exclude with a note. | [read] |
| 11 | pre_existing | `reid_eval/evaluation.py:44`; `reid_eval/report.py:280-282`; `reid_eval/aggregate.py:283-288` | Thresholds are set on **pooled**, unweighted validation negatives. The **headline "TAR @ FAR x"** is the **object-balanced** TAR. `threshold_comparison.csv` puts object-balanced TAR next to *pooled* measured FAR. | Readers take "TAR @ FAR 1 %" as balanced TAR at a balanced FAR of 1 %; the balanced FAR at that threshold can differ noticeably when a few object pairs dominate. | Label the headline as "object-balanced TAR at the threshold for pooled FAR x", or report a balanced-FAR threshold too. Put both FARs next to each other. | [read] |
| 12 | pre_existing | `reid_eval/accumulate.py:227-233`; `reid_data/loader.py:132` | There is no **time-gap** control. Every within-tracklet pair is a positive, including adjacent frames (5 fps). `timestamp_s` is loaded but never used. The Δposition bin helps only when positions are reliable. | Headline TAR is inflated by near-duplicate frames. On data without positions, nothing separates "same frame neighbourhood" from "re-appearance after occlusion", which is our case. | Add a Δt (or Δframe) axis or a minimum-gap filter, from `timestamp_s` or `frame`. | [read] |
| 13 | pre_existing | `reid_eval/evaluation.py:309-311,388-404` | Per-video and per-site thresholds are computed from as few negatives as there are. There is no warning (validation has one at `evaluation.py:45-46`). | thr-site with one small sibling video: t(FAR 0.1 %) from about 300 negatives equals the maximum negative (0.5927 in my test) **[ran]**. The FAR 0.1 % column is pure noise. | Skip or flag operating points with `n_negatives × FAR < 10` per unit, as validation already does. | [ran] |
| 14 | pre_existing | `selftest.py:36-39` | The selftest checks only that the expected folders and reports exist. **No metric value is checked.** | A regression in the counts would pass the selftest. | Add the brute-force check (as in `/tmp/kr/scripts/brute.py`: exact TAR, FAR, balanced TAR and AUC on the synthetic templates, with a tolerance). | [ran] |
| 15 | pre_existing | `reid_eval/evaluation.py:58-69`; `reid_eval/universal.py:82-88` | The preprocessing mode is chosen on validation by **pooled AUC**, not by the decision metric (TPR @ FPR 1 %). | Two modes with the same AUC but different low-FAR behaviour: the wrong one is kept. | Choose on validation TAR @ FAR 1 % (object-balanced), or make the criterion configurable. | [read] |
| 16 | pre_existing | `reid_eval/universal.py:102-107`; `reid_eval/report.py:268-271` | `full` and `plain` accumulate **the same pairs with the same thresholds** (identical headline numbers, deduplicated in the report). Six variants are run per model by default. | Double compute on large test sets. Measured: about 1.5 M pairs/s on CPU (6,000 crops: 12.5 s, max RSS 1.9 GB) **[ran]**. A site gallery of 30k crops is about 4.5e8 pairs, about 5 min per variant per model on CPU. | Derive `plain` from the `full` accumulators (sum over cells). Drop the duplicate default. | [ran] |
| 17 | nit | `reid_eval/templates.py:37-40` | Wrong diagnostics: `order_ok = not missing and not extra` reports **order_ok=True for a pure reorder**, and a duplicated row prints "0 missing, 0 extra, order_ok=True". | It fails correctly, but the message points the user at the wrong cause **[ran]**. | Compute `order_ok` by comparing order, and report duplicates. | [ran] |
| 18 | nit | `reid_eval/templates.py:41-44` | The npz `frame` array is never checked against the records. | A writer with misaligned frames is accepted **[ran]**. Harmless today (`frame` is unused downstream), but it is part of the declared contract. | Check `frame` too, or drop it from the format. | [ran] |
| 19 | nit | `reid_eval/accumulate.py:232-233` | Δazimuth uses `|a1-a2|` and then `360-d` if d > 180, with **no modulo**. | Values outside [-180, 360) give negative deltas, which silently land in the [0,5) bin (350 vs -370 gives -360) **[ran]**. | `d = abs((a1 - a2 + 180) % 360 - 180)`. | [ran] |
| 20 | nit | `reid_eval/accumulate.py:239` | If both crops have keypoint info but none is visible (union = 0), the pair goes to **unknown**, not IoU 0. | Heavily occluded pairs disappear from the keypoint axis. | Treat union = 0 with both known as IoU = 0 (or as its own bin). | [read] |
| 21 | nit | `evaluate.py:35` | `--bins` defaults to the relative `configs/bins_v3.yaml` (`run_eval.py:32` uses `HERE`). | Running `evaluate.py` from any other directory raises `FileNotFoundError: configs/bins_v3.yaml` **[ran]**. | Use `Path(__file__).parent / "configs" / ...`. | [ran] |
| 22 | nit | `reid_eval/export.py:47,56,64,71` | On a full resume, `dim` stays None, so the manifest gets `embedding_dim: null`. `cv2.imread` returning None is not caught (the crash is an obscure error inside `crop_for_mode` or the encoder). | Wrong manifest metadata, and unclear errors. | Read `dim` from the existing npz. Raise a clear error when the image cannot be read. | [read] |
| 23 | nit | `reid_eval/split.py:35` | `check_fingerprints` silently skips a set if any of its videos has no kept crops left. | The rebuilt-dataset check is bypassed, and the later failure is a bare `KeyError`. | Raise when a split video has no records. | [read] |
| 24 | nit | dead code and unused imports | `preprocess.py:21` `to_rgb_resized` (unused); `common.py:6,17` `REPO_ROOT` and `git_commit` (unused); `compare.py:176` `strict` (unused); unused imports at `evaluation.py:15` (`AXES`, `HEATMAPS`), `model_compare.py:20-22` (`Method`, `GREY`, `_f`), `site_matches.py:44` (`INK2`), `selftest.py:5` (`shutil`). | Noise only. | Remove. | [ran] (AST scan) |
| 25 | nit | duplicated logic | (a) `evaluation.py:341-465` and `483-596` are near-copies (threshold table, skip rows, median, `thresholds.json`, pass 2). (b) The variant list exists 4 times: `universal.py:20-21`, `all_methods.py:31-40`, `report.py:240-247`, `evaluation.py:292-306,469-480`. (c) Per-method tables exist both in `all_methods.py:110-170` and in `model_compare.py:59-109`, plus `report.write_variant_comparison` (a third "all methods" table). | Adding a variant means editing 4 places. They will drift. | One registry (key, folder suffix, label, oracle flag, unit). One `_run_units()` helper. | [read] |
| 26 | nit | stale references | `accumulate.py:160` ("README_reid_eval.md", not in the kit); "spec section N" in many docstrings (spec not shipped); `split.py:19-20` (`build_reid_crops.py`, not shipped); `make_split.py:4` (`D:/data/Re-ID_safe_test`). | Confusing for a new user. | Point to the kit's own docs. | [read] |
| 27 | nit | `reid_eval/matches.py:73` | Match sheets build the full N×N similarity matrix per video on one device. | Fine for about 2k crops (16 MB). A 30k-crop video needs 3.6 GB. | Compute row blocks per object. | [read] |
| 28 | nit | `reid_eval/accumulate.py:292`; `reid_eval/failures.py` | In `full` mode, "lowest positives" are collected only for Δposition < 1 m pairs. | Without reliable positions, the failure list of positives is empty. | Fall back to all positives when no position is known. | [read] |

**Verified correct [ran]: exact recount on the selftest data** (14 test videos, 5,595 positive and 20,699 negative pairs, `model_b__letterbox`). At every operating point (0.1, 1, 2, 5, 10 % and th 0.5), the pooled TAR, pooled FAR and object-balanced TAR from the kit equal the brute-force numpy values to 6 decimals. For example, at FAR 1 %: TAR 0.175871, FAR 0.011305, balanced TAR 0.176610, i.e. 234 FP. Pair definitions (unordered i<j, within the video), the `>=` tie rule and the object weights (1/C(n,2) for positives, 1/(n_a·n_b) for negatives) are therefore as documented.

**Verified correct [read]:**
- Thresholds use validation only (`evaluation.py:34-55`), and test is never touched.
- Held-out `thr-video` uses object folds: pairs across folds are excluded and the other fold's threshold is used (`accumulate.py:221-226,265-269`).
- Held-out `thr-site` is leave-one-video-out (`evaluation.py:399`).
- The bootstrap recomputes pooled metrics from the resampled sums (correct cluster resampling at video level).
- The paired comparison uses identical resamples for both models.
- Balanced accuracy = (TAR + TNR) / 2 (`metrics.py:121`).

---

## 3. What is missing for our goal (PLAN 2.2, 2.3, 2.6)

| need (PLAN) | status in the kit | gap |
|---|---|---|
| Evaluate ANY model from embeddings only (no model code) | **Partly.** The npz plus manifest format is model-agnostic, and `export_templates.py` wraps any `encode()` function. | Evaluation still needs the dataset root **with all JPEGs, 224x224** (finding 2). No converter exists from our problem-track format (metadata JSON, problem JSON, crops of arbitrary size) to `videos/<id>/meta.json`. |
| TPR @ FPR 1 % / 5 % (and 0.1 %) | **Yes.** `bins_v3.yaml` has 0.1/1/2/5/10 %, thresholds from validation, CIs over videos. | The FAR 0.1 % column is unreliable unless validation has ≥ 10k negatives. A warning exists for the global threshold only. |
| FP counts at those thresholds; FP per track and per hour | **No.** Only FAR and `n_neg` are written (FP = FAR × n_neg can be derived). | Add `fp_at_*` (and `fn_at_*`) columns to the summary, per-video, per-site and bin tables, plus FP per track (normalised by the number of objects) and FP per hour (needs the video duration or `effective_fps`; `timestamp_s` exists). |
| Crop acceptance rate per track against the track's reference gallery (2.2) | **No.** The object-balanced TAR is the mean over objects of the *within-object crop-pair* acceptance, which is close but is not a crop-vs-gallery acceptance. `per_object.csv` gives per-object pair TAR only at the **strictest** FAR (0.1 %). | Add a per-track metric: for each crop, accept if its similarity to the reference gallery (first k crops, or the other crops of the track; max or mean) is ≥ t. Report per track at 1 % and 5 %, then the mean over tracks with CIs. |
| 3D-aware matching accuracy per track at τ = 0.5/1/2 m (2.2, 2.3 "3D-aware versions") | **No.** `distance_m` is loaded and unused. Δposition (road-plane 2D distance between the two crops) exists only as a *difficulty axis*. | Implement it as a separate metric that needs a GT 3D position per crop and a candidate set (gallery of tracks). Decide the exact rule with the user first (PLAN 2.2 still says "interpretation to confirm"). |
| Difficulty bins Δposition / Δazimuth / occlusion / keypoints (2.6) | **Yes** for position, azimuth and keypoints (unknown bin when absent). Per-bin pooled, balanced and video-averaged values with CIs. | Occlusion has no unknown state (finding 1). Δposition is 2D on the road plane, not 3D. There is no Δt axis (finding 12). A per-bin result *per video* exists only through the per-video subfolders. |
| Per test video, then pooled and averaged with CIs; validation fixes the threshold (2.6) | **Yes.** `per_video.csv`, `video_averaged` with CI, a single validation threshold. | The bootstrap ignores clustering by site (finding 8). |
| Positives and negatives from GT, not from tracker output | **Depends on the input.** | The converter must map the GT track ID to `tracklet_id`. `identity_id` is unused (finding 3). |
| Rank-1 / mAP "for completeness" (2.3) | **No** (no grep hit). | Add from the same within-video similarity blocks (query = crop, gallery = other crops of the video, excluding same-frame crops). |
| Swap correction (2.1), attribute metrics (2.4), efficiency (2.5) | **No** (out of the kit's scope). | Separate tooling. |
| Missing position and keypoint data | **Handled:** pairs go to the "unknown" bin, and `plain`, site and gallery variants do not need them. | Occlusion (finding 1). `make_split` requires calibration by default (finding 4). The "lowest positives" failure list is empty without positions (finding 28). |

---

## 4. Recommended changes, in order

1. **Data contract for our data** (blocks everything else). Write a converter from problem tracks to `videos/<id>/meta.json` that uses the **GT track ID as `tracklet_id`**. In the kit, use `identity_id` for positives when it is present (finding 3). Stop requiring JPEGs and the 224x224 size at evaluation time (finding 2). Fail on an empty split and document `--no-require-calibration` (finding 4).
2. **Occlusion unknown bin** (finding 1), plus the azimuth modulo and keypoint union = 0 fixes (findings 19, 20). Freeze them as `bins_v4.yaml`, never by editing v3.
3. **Requested metrics:**
   - `fp_at_*` counts in every table, plus FP per track and per hour.
   - Per-track crop-vs-gallery acceptance at 1 % and 5 %.
   - Per-object TAR at every operating point, not only the strictest.
   - A Δt axis or minimum-gap filter (finding 12).
4. **Metric accuracy and honesty:**
   - Global, per-video and per-site AUC and EER from the 2,000-bin histograms (finding 5).
   - Label clearly what the headline TAR@FAR is (balanced TAR, pooled FAR), or add a balanced-FAR threshold (finding 11).
   - A site-clustered bootstrap (finding 8).
   - A low-negatives warning per unit (finding 13).
5. **Leakage hygiene:**
   - Remove `thr-global-oracle` from the defaults, or fix the README (finding 6).
   - Prefer or require a site-disjoint validation set, and surface `site_disjoint` and the split warnings in every report (finding 9).
   - Check `split_sha256` and `bins_sha256` for every model in the comparison (finding 10).
   - Compare methods on the same units (finding 7).
6. **3D-aware matching (PLAN 2.2)** as a separate module, once the rule and the metadata fields are confirmed with the user.
7. **Tests:** add the brute-force exact-count test and an AUC tolerance test to `selftest.py` (finding 14). Add a template-misalignment test, with corrected messages and a `frame` check (findings 17, 18).
8. **Clean-up:**
   - A single variant registry and a `_run_units` helper (finding 25).
   - Remove dead code and unused imports (finding 24).
   - Derive `plain` from the `full` accumulators (finding 16).
   - Choose the preprocessing mode on TAR@FAR 1 % (finding 15).
   - Fix stale references and the `evaluate.py --bins` default (findings 21, 26).
9. **Docs** (section 5).

---

## 5. README / DATASET_FORMAT / TEMPLATE_FORMAT vs code

| doc claim | code | verdict |
|---|---|---|
| DATASET_FORMAT.md:15-16 "Without calibration / keypoints ... bins are simply 'unknown' and everything else works" | `split.py:13` requires calibration by default, so 0 eligible videos and an empty split are written **[ran]**. The position bin depends on `position_reliable`, not on calibration. Occlusion has no unknown state. | **wrong** |
| DATASET_FORMAT.md:11 `video_id`, `n_crops` "required" | `loader.py:100` (`meta.get("video_id", video_id)`) and `loader.py:152` (`meta.get("n_crops", n_expected)`): both optional. | wrong (harmless) |
| DATASET_FORMAT.md:5 crops are 224x224 | Enforced at **evaluation** time too (`loader.py:177-183`, `evaluation.py:139`). | correct but too restrictive for "templates only" |
| TEMPLATE_FORMAT.md:26 canonical order = sorted by `(video_id, tracklet_id, frame)` | `loader.py:172` adds `crop_uid` as tie-break, and the string sort makes "v_10" sort before "v_2". | incomplete (a writer in another language may get it wrong; it fails loudly) |
| TEMPLATE_FORMAT.md:27 "fails loudly if any crop is missing, extra or reordered" | True **[ran]**, but the message mislabels reorders and duplicates, and `frame` is unchecked. | mostly correct |
| TEMPLATE_FORMAT.md:31 `preproc_mode` is `letterbox` or `unpad_stretch` | Never validated at evaluation. Any string works (fine for us). | loose |
| README.md:29 "`*-oracle` (opt-in)" | `universal.py:20` runs `thr-global-oracle` by default. | **wrong** |
| README.md:24 "+ a fixed threshold 0.5, set on the validation videos" | The fixed threshold is not set on anything (`bins_v3.yaml:13`). | wording |
| README.md:41 "AUC/EER from histograms" / `metrics.py:8-9` "2,000-bin ... for the global AUC" | The headline uses the 200-bin packs (`aggregate.py:184`) **[ran]**. | metrics.py docstring **wrong** |
| README.md:41 "CIs from a bootstrap over videos (never over pairs)" | True. Site-averaged values use a site bootstrap. Sites are not used as clusters for the video bootstrap. | correct, but see finding 8 |
| README.md:5 "No model code is needed ... only the saved templates" | The dataset meta.json **and all JPEGs** are also needed. | misleading |
| README.md:43 `--no-per-subset --no-match-sheets` skip reports and images | True (`universal.py:106-112`). | correct |
| `evaluate.py` docstring uses `--bins configs/bins_v1.yaml`, and the default is relative | Fails outside the kit directory **[ran]**. | nit |

---

## Appendix: what I ran (outputs in `/tmp/kr`)
- `selftest.py --quick --workdir /tmp/kr/st`: SELFTEST OK. Note: the fixed threshold 0.5 gives the same accuracy (0.6353) for model_b and model_c, because all synthetic similarities are below 0.5. The fixed threshold means nothing for uncalibrated embeddings.
- `/tmp/kr/scripts/brute.py`: exact recount (section 2, "Verified correct [ran]").
- `/tmp/kr/scripts/auc_err.py`: histogram AUC and EER error; threshold from 300 negatives.
- `/tmp/kr/scripts/edge.py`: no calibration, no site field, non-224 crop, azimuth wrap.
- `/tmp/kr/scripts/align.py`: template misalignment cases.
- `/tmp/kr/scripts/perf.py`: 2,000 crops in 1.0 s; 6,000 crops in 12.5 s; about 1.5 M pairs/s on CPU (4 threads); max RSS 1.9 GB.
- `evaluate.py` on a copy with one JPEG deleted: `FileNotFoundError`.
- `/tmp/kr/scripts/unused.py`: AST scan for unused imports.
