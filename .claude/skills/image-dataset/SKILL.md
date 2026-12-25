---
name: image-dataset
description: Turn a collection of loose vehicle photos (no video, no tracks) into a re-ID training set - make, model, years, colour and side per image with a local vision-language model, a readable ID per vehicle, question pages for a person, look-alike groups, generated extra views with a check. Use when asked to annotate or label car images for re-ID, give IDs from model and year, group photos of the same car, or augment photos with other views.
---

# Re-ID set from loose photos

Read `docs/IMAGE_DATASET.md` first: sections 1 (what is possible with which photos), 3 (workflow) and 6 (what not to do).

## 0. Ask this first
Does the collection hold several photos of the same physical vehicle, and does a folder or file name say which? The answer decides everything:

| Answer | Do |
|---|---|
| Yes, the name says it | `source.pattern` with `(?P<vehicle>...)`, `labels: photos`; skip step 2. On the sheets, look for one vehicle in two folders and two vehicles in one folder |
| Yes, but nobody knows which | all steps |
| No, one photo per vehicle | Say clearly that these photos hold no re-ID identity. Offer them as look-alikes and for generated views next to a set from annotated videos (`photos.min_images: 1`) |

Model + year + colour is never the identity. It becomes the name, the look-alike group (`gid`) and a reason NOT to join.

## 1. Describe
Config as in section 3 of the doc. The model server runs on the user's machine. Never set `vlm.allow_remote: true` unless the user says that these pictures may leave.
```bash
python -m internal_dataset describe --config <yaml>
```
Report how many images got a model (`with_model`). A low number on small crops is correct behaviour, not a bug; do not lower `vlm.min_agreement` to raise it.
Agreement is not proof: on 48 public photos a 4B model named the make right in about 9 of 10, the model in about 6 of 10, also when its answers agreed. Quote `model_names` from `ask`,
the share of right names on the own photos, whenever you report names. Use the 8B model or larger.

## 2. Ask a person
```bash
python -m internal_dataset ask --config <yaml>
```
Give the user the path in `next_page`, and say where the saved CSV goes (`<work>/answers/`). Run it again after each page and report `same_pairs_probably_left`, `same_confirmed`,
`model_names` and `contradicting_vehicles`. Do not answer the pages yourself: published vision-language models are clearly worse than people at front against rear, and a wrong "same" mixes two
vehicles. If `same_confirmed` is below about 95 %, tell the user: click "cannot tell" more often, or let a second person answer.

## 3. Build and review
```bash
python -m internal_dataset build --config <yaml>
```
Then review the sheets as in skill `internal-dataset`, step 4. Tell the user `lookalikes_nobody_told_apart`, `with_model`, and train / val vehicles.

## 4. Generated views (optional)
```bash
python -m internal_dataset synth --config <yaml> --set synth.generator=<folder:dir or module:function> --set synth.check_views=true
```
Read `real_photos_nearest_to_their_own_vehicle` first. Below 0.5 the check is blind: a person must look at `sheets/generated_*.jpg` and delete wrong image files. `passed_the_checks` below about
0.5 means a bad generator for these photos. Check the licence of the generator (section 5 of the doc) before a run.

## 5. Train
Skill `internal-train`. To know if generated views help, compare `--set data.internal.synthetic_max=0` with the default, two seeds each. Without that comparison, do not claim a gain.
