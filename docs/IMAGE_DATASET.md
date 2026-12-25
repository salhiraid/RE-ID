# A re-ID set from loose photos (no video)

Code: `internal_dataset/` (`describe.py`, `ask.py`, `link.py`, `synth.py`, and `build` with `labels: photos`). Options: `configs/internal_dataset.yaml`. Skill: `image-dataset`.
For videos see `docs/INTERNAL_DATASET.md`; a set from photos has the same files and trains with the same command.
Status: the workflow is tested on drawn vehicles, the naming on 48 public car photos with a small model (section 7). **Not run yet: our own photos, the 8B model, any image generator.**

## 1. The answer in short

| Question | Answer |
|---|---|
| Can make, model and year be the ID? | **No.** Ten white Peugeot 208 of 2020 are ten vehicles. With one ID for all, the model learns to ignore what separates them, and that is what a tracker needs. |
| What are they good for? | Three things: photos of different models are never one vehicle; same model and colour = look-alikes, the best training pairs; and a readable name. |
| What is the ID then? | One number per physical vehicle, with the name in front: `white_peugeot_208_2019-2023_0042`. |
| Who decides that two photos show one vehicle? | The AI sorts and proposes, a person says "same" or "different" on a prepared page. |
| How do we get several views? | First real photos of the vehicle from other sides. Then generated views for small turns, and only those that pass a check. |

**The first thing to find out: does the collection hold several photos of the same physical vehicle?**

| Your photos | What is possible |
|---|---|
| Several photos per vehicle, and a folder or file name says which | Best case, no questions needed: `source.pattern` with a `vehicle` group (section 3) |
| Several photos per vehicle, nobody knows which | The workflow of section 3 |
| One photo per vehicle (adverts, web pictures) | There is no real pair, so no re-ID identity can be learned from them alone. They help as extra look-alikes and with generated views (`photos.min_images: 1`), next to a set from our own videos. Do not expect more. |

## 2. What the state of the art says

Read in the papers themselves, except where marked.

| Finding | Source | What we do |
|---|---|---|
| Front photo against at least 3 rear photos, pick the same vehicle: people 92-94 %, best vision-language model 76.6 %, a plain frozen encoder (SigLIP2) 74.0 % (no clear difference between the two). Small targets hurt the models, hardly the people. Our task is harder: thousands of photos instead of a few | Front-to-Back, [arXiv 2609.39492](https://arxiv.org/abs/2609.39492) | The machine proposes, a person decides |
| In VeRi-776 and VERI-Wild at least 90 % of the test vehicles have a twin of the same type, model and colour in training; on unseen types the published models lose up to 30 % mAP | [arXiv 2606.01981](https://arxiv.org/abs/2606.01981) | Validation gets whole models that training never sees (`photos.unseen_models`) |
| Make + model + generation from images of a self-driving car: 98 % with the best cloud model, 75 % with the weakest, several images per vehicle, "null if unsure", occlusion asked first | Aurora, [arXiv 2605.21747](https://arxiv.org/abs/2605.21747) | `describe` asks "clear?" first, allows `null`, asks several times, and a value counts only when the answers agree |
| Make + model from ordinary videos: 61 % and 67 % on two sets | [arXiv 2508.01387](https://arxiv.org/abs/2508.01387) | Do not trust the names blindly: `ask` measures them |
| Photo -> 3D model -> turned view: +14 and +21 points mAP for persons between ground and air. Turns of +-30 degrees were best; larger ones invent texture. Half of each batch generated, mixed in slowly | 3D-LENS, ECCV 2026, [arXiv 2604.26520](https://arxiv.org/abs/2604.26520) | Turns of 30 degrees, real photos first, generated ones from epoch 10 |
| Throwing away the worst half of the 3D models and trusting only the areas that the photo shows: +3.7 points more, and larger turns become useful | 3D-VITAL, NeurIPS 2026, [arXiv 2610.16692](https://arxiv.org/abs/2610.16692) | Every view is checked against real photos |
| Generated vehicle images simply added to the training data are "not satisfactory", because their look differs from real images | VehicleGAN, [arXiv 2311.16278](https://arxiv.org/abs/2311.16278) (abstract) | One generated view per vehicle and batch, marked in `crops.csv` |
| 1.7 million generated vehicle images helped as pre-training; details such as stickers come out wrong | VehicleMAE / DiffVERI, [ICCV 2025](https://iccv.thecvf.com/media/iccv-2025/Slides/1394.pdf) (search summary only) | A generated view is never proof of an identity and never in validation |

I found no published gain from generated views for **vehicle** re-ID with one photo per car. For us it is an experiment with a check, not a known improvement.

Collections with make, model and year, useful to test or fine-tune the naming, not as re-ID identities: CompCars (1,716 models), VMMRdb (9,170 classes, 1950-2016), DVM-CAR (899 UK
models, 8 sides, non-commercial licence). Check each licence before use.

## 3. The workflow

```yaml
# /data/photos/v1.yaml
source: {type: folder, root: /data/photos/images, pattern: '(?P<photo>[^/]+)_\d+\.jpg'}   # photo = the picture a crop was cut from, null if not known
labels: photos
work: /data/photos/work       # descriptions, pages, answers
out_dir: /data/photos/set_v1
```
Every image must be one vehicle cut out of its photo, as a detector does it. Copies of the same picture are removed.

**If the folder or file name says the vehicle**, only `pattern` changes, step 1 gives the names, and step 2 is not needed:
```yaml
source: {type: folder, root: /data/photos/images, pattern: '(?P<vehicle>[^/]+)/'}         # images/car_017/a.jpg, images/car_017/b.jpg
# source: {type: folder, root: /data/photos/images, pattern: '(?P<vehicle>[^/_]+)_[^/]*$'}  # images/017_a.jpg, images/017_b.jpg
```
Is it known for a part only, make the group optional, for example `'(?P<vehicle>car_\d+)?'`: `ask` then asks about the other photos. Two known vehicles are never joined, so
one vehicle must not have two folders.

**1. Names.** Start a vision-language model on your own server, then describe every image. The pictures stay in your network: another address is refused unless
`vlm.allow_remote: true`.
```bash
vllm serve Qwen/Qwen3-VL-8B-Instruct --port 8000
```
```bash
python -m internal_dataset describe --config /data/photos/v1.yaml
```
Result per image: make, model, production years of that generation, colour, body, visible side, special marks. Unknown stays unknown. Licence plates are neither read nor stored.
Left or right gets its own short question, asked for the picture and its mirror image. If the two answers do not swap, the side stays unknown (section 7 says why).

**2. Questions.** `ask` writes one HTML page. It opens in any browser and works offline. One vehicle is on the left, up to 8 candidates on the right: click the same vehicle, press Enter.
```bash
python -m internal_dataset ask --config /data/photos/v1.yaml
```
Put the saved `page_001.csv` into `work/answers/` and run `ask` again for the next page. It prints how many "same" pairs are probably left, how often a second look confirmed the first
answer, and how many model names were right. Stop when few pairs are left. "Cannot tell" is a good answer; a wrong "same" is the worst one. A name that is
clicked as wrong is removed from that vehicle.

**3. Build.**
```bash
python -m internal_dataset build --config /data/photos/v1.yaml
```
**4. Generated views** (optional), section 5.

**5. Train** as in `docs/INTERNAL_DATASET.md` section 6, with `data.internal.root=/data/photos/set_v1`.

## 4. How identities are made

1. The encoder compares the photos. Encoders put two different cars seen from the front closer than the front and the rear of one car, so the average of every side is subtracted first.
2. From the answers a small score learns how much similarity, model, colour and side count.
3. A "same" is used only after a second look, on another page. A "different" that the score finds surprising is asked again too. Answers that contradict each other (A = B, B = C,
   A is not C) are asked a third time, then left out.
4. The machine may join photos alone only above a level that was right in at least 95 % of the answered pairs, tested on answers it had not learned from, separately for the same side
   and for other sides. With a weak encoder this never happens and the person answers everything.
5. Never joined by the machine: photos with another make, model, generation or colour, and two vehicles from one photo.
6. Look-alikes that nobody told apart may be one car. They are kept, but never meet in a batch or a metric as "different" (they get different names in the column `video`: `set0`, `set1`).

**What it costs**, simulated with 600 photos of 200 vehicles (a drawn scene; a person who makes a share of errors):

| Errors of the person | after 2,100 - 2,500 answers | after 3,700 - 4,500 answers (about 500 screens) |
|---|---|---|
| 0 % | 100 % of the joined pairs right, 64 % of all pairs found | 100 % right, 94 % found |
| 2 % | 100 % right, 60 % found | 95 % right, 87 % found |
| 5 % | 95 % right, 54 % found | 89 % right, 78 % found |

All pairs would be 179,700 questions. The person's care matters more than the number of answers: let two people answer different pages, and look at `same_confirmed`.

## 5. Generated views

```bash
python -m internal_dataset synth --config /data/photos/v1.yaml --set synth.generator=folder:/data/photos/renders
```
The generator is exchangeable: a folder filled by any tool (`<folder>/<image name without .jpg>/+30.png` and `-30.png`), or a Python function `module:function(image, turn, azimuth)`.

A view stays only if (1) the encoder ties it to its own vehicle, against all others, as well as it does with real photos from another side, (2) the paint is the same and the picture
was really turned, (3) with `synth.check_views: true`, the vision-language model sees the wanted side and does not name another model.

Measured on drawn vehicles: with an encoder that sees individual marks, 89 % of the right views and 5 % of views with invented marks pass. With a weak encoder **89 % of both** pass, so
the check is blind. The report says which case you have: `real_photos_nearest_to_their_own_vehicle` should be above 0.5, else look at every pair in `sheets/generated_*.jpg` and
delete the image files that are wrong.

`synth` needs at least 30 real photos with a partner from another side, to know what "good" is.

A 3D tool is closest to the evidence (3D-LENS, 3D-VITAL): the turned picture comes from one fixed model of the car. Any of them can fill the folder.

| Tool | Licence, as far as I could check it | Needs |
|---|---|---|
| Qwen-Image-Edit-2511 with the camera-angle LoRA of fal (turns the picture directly, steps of 45 degrees). Ready: `synth.generator=internal_dataset.generators:qwen_edit`, `synth.turns=[-45, 45]` | both Apache 2.0 | one large GPU; not run yet |
| SAM 3D Objects (photo -> 3D) | SAM License, read it | GPU with at least 32 GB |
| TRELLIS.2 (photo -> 3D) | MIT, but it uses NVIDIA render libraries with their own terms | GPU with at least 24 GB |
| Hunyuan3D-2.1 | **does not cover the EU, the UK and South Korea** | - |

## 6. What not to do

- One ID per "model + year + colour".
- Join front and rear photos because the model and colour fit.
- Generated images in validation: the result would measure the generator.
- Use licence plates to join photos without a decision of the person responsible for data protection. Plates are personal data in the EU. It would be the most reliable link, and it is
  not implemented on purpose.

## 7. What is verified, and what is not

**Measured on real photos**: 48 public web photos (Stanford Cars, mostly US models up to 2012) with Qwen3-VL-4B, the small version of the recommended model.

| 48 photos | Make right | Model right | Model and year right |
|---|---|---|---|
| As they are, one answer | 44 of 47 named | 26 of 47 named | 24 |
| Shrunk to 96 px on the long side, one answer | 40 of 46 | 24 of 45 | 22 |
| 96 px, 3 answers, at least 2 agree (`min_agreement: 0.6`, the default) | 40 of 44 | 25 of 42 | 23 |
| 96 px, 3 answers, all agree (`min_agreement: 0.9`) | 36 of 39 | 17 of 25 | 15 |

- The make is reliable. **The model is wrong in about 4 of 10 photos, also when the answers agree**, because the same mistake is repeated. (A few of these are the same
  car under the name of another market, such as Hyundai i30 for Elantra Touring; we counted them as wrong.) A click on the name in `ask` removes it;
  a larger model should do better (98 % with the best cloud model in the Aurora paper), but that is not measured here.
- A wrong model does harm: two photos of one vehicle with different model names are not joined automatically. So read `model_names` that `ask` prints, and take a larger
  model if many names are wrong.
- **Left and right**: asked in the long question, the model said "nose left" for all 32 rear pictures (16 photos and their mirror images), so half were wrong. The short question for
  the wheel at the far end was right for 31 of 32 rear and 31 of 32 front pictures. The question was chosen on these same photos, so it was
  tried on 20 other front views together with the mirror check: 18 right, 0 wrong, 2 unknown.
  The complete `describe` step was then right on 11 of 11 rear photos (from the 16 above), 7 of them with the nose to the right.

Verified with drawn vehicles (`internal_dataset/tests/test_photos.py`): the whole workflow, several answers per image and "unknown", restart after a stop, no picture to a foreign server,
contradicting answers, the page in a real browser, unseen models in validation, the check of generated views, and training batches with a limit on generated views.

Not verified:
- how often the names are right on **our** crops (`ask` measures it: `model_names`). European models, night and rear views at a distance are not in the test above;
- `generators.qwen_edit`: only its input and output are tested, with a stand-in for the model;
- the number of answers needed with real photos;
- that generated views help. Test it: `data.internal.synthetic_max=0` against `1`, two seeds each;
- all options marked "(untuned)".
