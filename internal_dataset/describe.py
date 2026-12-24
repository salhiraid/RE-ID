"""Make, model, years, colour, visible side and special marks of a vehicle image, from a vision-language model that runs on your own machine.

    vllm serve Qwen/Qwen3-VL-8B-Instruct --port 8000              # any server with the OpenAI chat API works
    python -m internal_dataset describe --config <yaml>           # -> attributes.jsonl, one line per image; run again to continue

"White Peugeot 208, 2019-2023" is NOT an identity: many cars match it. It says which images can NOT be one vehicle, and which different vehicles look alike.

Such a model answers even when it cannot know. So every image is asked several times with small changes, and a value counts only when the answers
agree (`votes`, `min_agreement`); otherwise it is unknown. Pictures leave this machine only with allow_remote: true.
"""
from __future__ import annotations

import base64
import ipaddress
import json
import logging
import re
import socket
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .attributes import COLOURS, VERI_TYPES

log = logging.getLogger("internal_dataset")

ENDS, POINTS = ("front", "rear", "none"), ("left", "right", "camera")
# The model is asked what it sees in the picture, not "left or right side of the vehicle", which such models mix up. A vehicle whose nose points to
# the left edge of the picture shows its own left side. (visible end, nose points to) -> azimuth as in views.py.
AZIMUTH = {("front", "camera"): 0.0, ("front", "left"): 45.0, ("none", "left"): 90.0, ("rear", "left"): 135.0, ("rear", "camera"): 180.0,
           ("rear", "right"): -135.0, ("none", "right"): -90.0, ("front", "right"): -45.0}

STILL_BUILT = 2100
PROMPT = """The picture shows one vehicle cut out of a photo. Describe the vehicle in the centre, not a vehicle or object that covers it.
First decide if it is clear: not mostly hidden, not too small or blurred to recognise details. If it is not clear, set "clear" to false.
Use null for everything that you cannot really see or recognise. A wrong answer is worse than null.
- make, model: for example "Peugeot", "208". The model without trim, engine or generation.
- year_from, year_to: the production years of this generation (or facelift) of the model; year_to null if it is still built.
- body, colour: of the paint, not of the light.
- end: which end of the vehicle is visible: "front", "rear", or "none" for a pure side view.
- nose_points_to: towards which edge of the picture the front of the vehicle points: "left", "right", or "camera" for a straight front or rear view.
- marks: things that set this one vehicle apart from others of the same model: roof box, sticker, lettering, dent, missing hubcap, special wheels, tow bar.
  Never read, write or describe the licence plate.
Answer with one JSON object and nothing else, with the keys clear, make, model, year_from, year_to, body, colour, end, nose_points_to, marks.
""" + f"body is one of: {', '.join(VERI_TYPES)}. colour is one of: {', '.join(COLOURS)}."

# Left or right needs its own question. Measured with Qwen3-VL-4B on 16 rear photos and their mirror images: nose_points_to said "left" for all 32. Asked for the
# wheel at the far end it was right 31 times, and 31 of 32 on front views. Asked for the wheel at the near end it says "left" too often again.
WHEELS = "Look at the wheels of the vehicle. Is its {far} wheel to the left or to the right of its {near} wheel in the picture? Answer with one word: left or right."


def _null(kind, **kw):
    return {"anyOf": [{"type": kind, **kw}, {"type": "null"}]}


SCHEMA = {"type": "object", "additionalProperties": False,
          "properties": {"clear": {"type": "boolean"}, "make": _null("string"), "model": _null("string"), "year_from": _null("integer"), "year_to": _null("integer"),
                         "body": _null("string", enum=list(VERI_TYPES)), "colour": _null("string", enum=list(COLOURS)), "end": _null("string", enum=list(ENDS)),
                         "nose_points_to": _null("string", enum=list(POINTS)), "marks": {"type": "array", "items": {"type": "string"}, "maxItems": 5}}}
SCHEMA["required"] = list(SCHEMA["properties"])


# ---- names ---------------------------------------------------------------------------------------------------------------

MAKES = {"vw": "volkswagen", "mercedes": "mercedes benz", "chevy": "chevrolet", "ds automobiles": "ds", "range rover": "land rover", "tesla motors": "tesla",
         "alfa": "alfa romeo", "mini cooper": "mini", "ssang yong": "ssangyong", "lynk and co": "lynk co", "vauxhall": "opel"}  # Vauxhall = Opel models


def plain(text) -> str:
    """Lower case, no accents, single spaces: 'Citroën C-Elysée' -> 'citroen c elysee'."""
    text = unicodedata.normalize("NFKD", str(text or "")).encode("ascii", "ignore").decode().lower()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())


def names(make, model) -> tuple:
    """Canonical (make, model) or None for what is not known. The generation goes: 'VW', 'Golf VII' -> 'volkswagen', 'golf' (the years hold it)."""
    raw, bad = plain(make), {"", "unknown", "none", "null", "n a", "other", "generic"}
    if raw in bad:
        return None, None
    make, model = MAKES.get(raw, raw), plain(model)
    for prefix in {raw, make}:
        model = re.sub(rf"^{re.escape(prefix)}\b ?", "", model)
    model = re.sub(r" (mk ?\w+|gen(eration)? ?\w+|\w+ gen(eration)?|ii|iii|iv|vi|vii|viii|ix|phase ?\d|facelift)$", "", model).strip()
    return make, (None if model in bad else model)


def model_key(a: dict) -> tuple | None:
    """(make, model without spaces), None when the model is not known."""
    return (a["make"], a["model"].replace(" ", "")) if a.get("make") and a.get("model") else None


def same_model(a: dict, b: dict) -> bool | None:
    """True / False when both descriptions are known well enough to say it, else None. Years that lie more than 3 years apart are two generations."""
    if not a.get("make") or not b.get("make"):
        return None
    if a["make"] != b["make"]:
        return False
    if not a.get("model") or not b.get("model"):
        return None
    if model_key(a) != model_key(b):
        return False
    if a.get("years") and b.get("years") and (a["years"][1] + 3 < b["years"][0] or b["years"][1] + 3 < a["years"][0]):
        return False
    return True


def years_text(a: dict) -> str:
    """2019-2023, 2019-now, or empty."""
    return f"{a['years'][0]}-{a['years'][1] if a['years'][1] < STILL_BUILT else 'now'}" if a.get("years") else ""


def label(a: dict) -> str:
    """white_peugeot_208_2019-2023, with 'unknown' for a missing colour or make."""
    years = years_text(a)
    parts = [a.get("colour") or "unknown", a.get("make") or "unknown", a.get("model"), years]
    return "_".join(p.replace(" ", "-") if p is not years else p for p in parts if p)


# ---- one answer out of several ---------------------------------------------------------------------------------------------

def _agreed(values, weights, need: float):
    """The value with the largest weight if it holds at least `need` of the total weight (None = 'unknown' counts in the total)."""
    total = Counter()
    for v, w in zip(values, weights):
        total[v] += w
    total_w = sum(total.values())
    best = max((v for v in total if v is not None), key=lambda v: (total[v], str(v)), default=None)
    share = total[best] / total_w if best is not None and total_w > 0 else 0.0
    return (best, round(share, 3)) if share >= need else (None, round(share, 3))


def vote(rows: list[dict], need: float) -> dict:
    """Combine descriptions (several answers about one image, or the images of one vehicle) into one; a field without agreement is None."""
    w = [r.get("weight", 1.0) for r in rows]
    out = {}
    out["make"], out["make_agreement"] = _agreed([r.get("make") for r in rows], w, need)
    key = [r["model"].replace(" ", "") if r.get("model") and r.get("make") == out["make"] else None for r in rows]
    model, out["model_agreement"] = _agreed(key, w, need) if out["make"] else (None, 0.0)
    out["model"] = next((r["model"] for r, k in zip(rows, key) if k == model), None) if model else None
    years = [r["years"] for r, k in zip(rows, key) if model and k == model and r.get("years")]
    out["years"] = [int(v) for v in np.median(years, axis=0).round()] if years else None
    for f in ("colour", "body", "azimuth"):
        out[f], out[f"{f}_agreement"] = _agreed([r.get(f) for r in rows], w, need)
    seen = Counter(m for r in rows for m in {plain(m) for m in r.get("marks") or []} if m)
    out["marks"] = [m for m, _ in seen.most_common(5)]
    return out


def parse(text: str) -> dict:
    """One answer of the server -> the fields of `vote`. An unusable answer is a vote for 'unknown'."""
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        d = {}
    if not isinstance(d, dict) or not d.get("clear"):
        d = {k: d.get(k) for k in ("colour", "end", "nose_points_to")} if isinstance(d, dict) else {}  # not clear: no make or model, whatever it says
    make, model = names(d.get("make"), d.get("model"))
    y = [d.get("year_from"), d.get("year_to")]
    y[1] = y[1] or STILL_BUILT
    years = [int(y[0]), int(min(y[1], STILL_BUILT))] if model and isinstance(y[0], int) and isinstance(y[1], int) and 1950 <= y[0] <= y[1] else None
    marks = [d["marks"]] if isinstance(d.get("marks"), str) else d["marks"] if isinstance(d.get("marks"), list) else []
    marks = [str(m) for m in marks if m and not re.search(r"plate|immatric", str(m), re.I)]
    end = "none" if d.get("end") == "side" else d.get("end")  # a real model answers so without a JSON schema
    return {"make": make, "model": model, "years": years, "colour": d.get("colour") if d.get("colour") in COLOURS else None,
            "body": d.get("body") if d.get("body") in VERI_TYPES else None, "azimuth": AZIMUTH.get((end, d.get("nose_points_to"))), "marks": marks}


# ---- the server ----------------------------------------------------------------------------------------------------------

def is_local(url: str) -> bool:
    """True when every address of the host is this machine or a private network."""
    try:
        found = {i[4][0] for i in socket.getaddrinfo(urllib.parse.urlsplit(url).hostname, None)}
    except OSError:
        return False
    return bool(found) and all(ipaddress.ip_address(a.split("%")[0]).is_private or ipaddress.ip_address(a.split("%")[0]).is_loopback for a in found)


class Client:
    """Asks one image `votes` times. cfg: section `vlm` of the config."""

    def __init__(self, cfg: dict):
        self.cfg, self.url = cfg, cfg["url"].rstrip("/") + "/chat/completions"
        local = is_local(cfg["url"])
        if not local and not cfg["allow_remote"]:
            raise SystemExit(f"vlm.url {cfg['url']} is not on this machine or a private network (or its name is unknown): the pictures would leave. Run the "
                             "model yourself, or set vlm.allow_remote: true if the owner of the data agrees")
        self.open = urllib.request.build_opener(*([urllib.request.ProxyHandler({})] if local else [])).open

    def _views(self, img):
        """The image, then slightly closer cuts and other brightness, so that a guess changes and a real recognition does not."""
        h, w = img.shape[:2]
        for k in range(self.cfg["votes"]):
            m = 0.03 * k
            cut = img[int(m * h):h - int(m * h), int(m * w):w - int(m * w)]
            cut = np.clip(cut * (1.0 + 0.15 * ((k + 1) // 2) * (-1) ** k), 0, 255).astype(np.uint8)
            s = max(1.0, 448 / max(cut.shape[:2]))
            yield cv2.resize(cut, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC) if s > 1 else cut

    def _post(self, img, k: int, text: str = PROMPT, schema: dict | None = SCHEMA) -> str:
        jpg = base64.b64encode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()).decode()
        body = {"model": self.cfg["model"], "temperature": 0.0 if k == 0 else 0.7, "seed": k, "max_tokens": 400 if schema else 8,
                "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{jpg}"}},
                                                            {"type": "text", "text": text}]}]}
        if schema:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "vehicle", "schema": schema, "strict": True}}
        req = urllib.request.Request(self.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        for attempt in range(3):
            try:
                with self.open(req, timeout=self.cfg["timeout_s"]) as r:
                    return json.load(r)["choices"][0]["message"]["content"] or ""
            except urllib.error.HTTPError as e:
                if e.code < 500 or attempt == 2:
                    raise SystemExit(f"{self.url} answered {e.code}: {e.read()[:300].decode(errors='replace')}") from None
            except OSError as e:
                if attempt == 2:
                    raise SystemExit(f"no answer from {self.url}: {e}. Is the model server running?") from None
        return ""

    def describe(self, img) -> dict:
        views = list(self._views(img))
        answers = [parse(self._post(v, k)) for k, v in enumerate(views)]
        for a in answers:  # the votes decide how far the vehicle is turned, _nose decides to which side
            a["azimuth"] = None if a["azimuth"] is None else abs(a["azimuth"])
        if min(img.shape[:2]) < self.cfg["min_side_px"]:  # too small to recognise a model: agreement would only show that it repeats its guess
            for a in answers:
                a.update(make=None, model=None, years=None)
        out = vote(answers, self.cfg["min_agreement"])
        if out["azimuth"] not in (None, 0.0, 180.0):
            nose = self._nose(views[0], out["azimuth"] < 90)
            out["azimuth"] = None if nose is None else out["azimuth"] if nose == "left" else -out["azimuth"]
        return out

    def _nose(self, img, front: bool) -> str | None:
        """Edge of the picture that the nose points to. Asked for the picture and its mirror image: a model that only repeats its habit gives the same
        answer twice, and then the side is unknown."""
        text = WHEELS.format(far="rear", near="front") if front else WHEELS.format(far="front", near="rear")
        said = [re.findall(r"left|right", self._post(v, 0, text, None).lower()) for v in (img, img[:, ::-1])]
        if [len(set(s)) for s in said] != [1, 1] or said[0][0] == said[1][0]:
            return None
        return {"left": "right", "right": "left"}[said[0][0]] if front else said[0][0]


# ---- files ---------------------------------------------------------------------------------------------------------------

def read_attributes(path) -> dict:
    """{uid: description}. A half-written last line (the run was stopped) is ignored."""
    out, path = {}, Path(path)
    for line in path.read_text(encoding="utf-8").splitlines() if path.is_file() else ():
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        out[d.pop("uid")] = d
    return out


def run(crops, read, cfg: dict, path) -> dict:
    """Describe every crop that is not in `path` yet and append it. read(crop) -> BGR image. Returns the counts."""
    client, path = Client(cfg), Path(path)
    done = read_attributes(path)
    todo = [c for c in crops if c.uid not in done]
    path.parent.mkdir(parents=True, exist_ok=True)
    text = path.read_text(encoding="utf-8") if path.is_file() else ""
    if text and not text.endswith("\n"):
        path.write_text(text[:text.rfind("\n") + 1], encoding="utf-8")
    log.info("%d images described before, %d to do", len(done), len(todo))
    with open(path, "a", encoding="utf-8") as f, ThreadPoolExecutor(cfg["workers"]) as pool:
        size = 4 * cfg["workers"]
        for i in range(0, len(todo), size):
            part = todo[i:i + size]
            for c, d in zip(part, pool.map(lambda c: client.describe(read(c)), part)):
                done[c.uid] = d
                f.write(json.dumps({"uid": c.uid, **d}) + "\n")
            f.flush()
    rows = [done[c.uid] for c in crops]
    return {"images": len(rows), "new": len(todo), **{f"with_{k}": sum(r[k] is not None for r in rows) for k in ("make", "model", "years", "colour", "azimuth")},
            "models": Counter(f"{r['make']} {r['model']}" for r in rows if r["model"]).most_common(20)}
