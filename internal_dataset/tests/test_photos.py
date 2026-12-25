"""Loose photos: descriptions, questions, vehicles, the finished set and the generated views, on drawn vehicles with known answers."""
from __future__ import annotations

import base64
import contextlib
import io
import json
import shutil
import threading
import unittest
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from internal_dataset import __main__ as cli
from internal_dataset import ask as Q
from internal_dataset import build as B
from internal_dataset import describe as D
from internal_dataset import groups as G
from internal_dataset import link as L
from internal_dataset.read import read_dataset
from internal_dataset.sources import Crop
from internal_dataset.synth import cut_out, synth
from internal_dataset.tests import helpers as H
from internal_dataset.tests.test_build import Base, rows

LOOKS: dict = {}  # uid -> how the vehicle looks and its side, for the generators below


def answer(**kw) -> str:
    base = {"clear": True, "make": "Peugeot", "model": "208", "year_from": 2019, "year_to": None, "body": "hatchback", "colour": "white", "end": "front",
            "nose_points_to": "left", "marks": []}
    return json.dumps({**base, **kw})


class NameTests(unittest.TestCase):
    def test_spellings_of_one_model(self):
        for make, model, want in (("VW", "Golf VII", ("volkswagen", "golf")), ("Volkswagen", "volkswagen golf mk7", ("volkswagen", "golf")),
                                  ("Citroën", "C-Elysée", ("citroen", "c elysee")), ("Mercedes-Benz", "C-Class", ("mercedes benz", "c class")),
                                  ("Tesla", "Model X", ("tesla", "model x")), ("BMW", "X5", ("bmw", "x5")), (None, "208", (None, None)), ("unknown", "x", (None, None)),
                                  ("Renault", None, ("renault", None))):
            self.assertEqual(D.names(make, model), want)

    def test_same_model(self):
        a = {"make": "volkswagen", "model": "id 3", "years": [2019, 2023]}
        self.assertTrue(D.same_model(a, {"make": "volkswagen", "model": "id3", "years": None}))
        self.assertFalse(D.same_model(a, {"make": "volkswagen", "model": "id4", "years": None}))
        self.assertFalse(D.same_model(a, {"make": "volkswagen", "model": "id 3", "years": [2005, 2012]}))
        self.assertTrue(D.same_model(a, {"make": "volkswagen", "model": "id 3", "years": [2015, 2017]}))  # the years are an estimate
        self.assertIsNone(D.same_model(a, {"make": "volkswagen", "model": None}))
        self.assertIsNone(D.same_model(a, {}))

    def test_label(self):
        self.assertEqual(D.label({"colour": "white", "make": "alfa romeo", "model": "giulia", "years": [2016, 2100]}), "white_alfa-romeo_giulia_2016-now")
        self.assertEqual(D.label({}), "unknown_unknown")
        self.assertEqual([D.years_text(a) for a in ({"years": [2010, D.STILL_BUILT]}, {"years": [2010, 2014]}, {})], ["2010-now", "2010-2014", ""])


class AnswerTests(unittest.TestCase):
    def test_what_counts_as_known(self):
        rs = [D.parse(answer()), D.parse(answer(model="2008")), D.parse("Sure! ```json\n" + answer(colour="black") + "\n```")]
        v = D.vote(rs, 0.6)
        self.assertEqual((v["make"], v["model"], v["years"], v["colour"], v["azimuth"]), ("peugeot", "208", [2019, 2100], "white", 45.0))
        self.assertEqual(v["model_agreement"], 0.667)
        self.assertIsNone(D.vote([*rs, D.parse(answer(model="308"))], 0.6)["model"])
        self.assertEqual(D.vote([*rs, D.parse(answer(model="308"))], 0.6)["make"], "peugeot")

    def test_unclear_or_broken_answers_name_no_model(self):
        for text in (answer(clear=False), "I cannot say", "{broken", "[1]", None):
            r = D.parse(text)
            self.assertIsNone(r["make"])
            self.assertIsNone(r["model"])
        self.assertEqual(D.parse(answer(clear=False))["colour"], "white")
        self.assertIsNone(D.parse(answer(year_from=2030, year_to=2020))["years"])

    def test_side_follows_from_the_picture(self):
        for end, nose, want in (("front", "right", -45), ("rear", "left", 135), ("none", "left", 90), ("rear", "camera", 180), ("side", "right", -90), ("none", "camera", None), (None, None, None)):
            self.assertEqual(D.parse(answer(end=end, nose_points_to=nose))["azimuth"], want)

    def test_plates_are_not_stored(self):
        self.assertEqual(D.parse(answer(marks=["roof box", "licence plate AB-123-CD"]))["marks"], ["roof box"])
        self.assertEqual(D.parse(answer(marks="roof rack"))["marks"], ["roof rack"])  # seen with a real model
        self.assertEqual(D.parse(answer(marks=None))["marks"], [])


class ServerTests(Base):
    """describe against a small server with the OpenAI chat API."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.seen, cls.end, cls.habit = [], "front", None

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                cls.seen.append(body)
                code = 400 if body["model"] == "missing" else 200
                parts = body["messages"][0]["content"]
                if "response_format" in body:
                    text = answer(model="208" if body["seed"] < 2 else "2008", end=cls.end)
                else:  # the question about the wheels: the far one is on the bright side of the test pictures
                    img = cv2.imdecode(np.frombuffer(base64.b64decode(parts[0]["image_url"]["url"].split(",")[1]), np.uint8), 0)
                    w = img.shape[1] // 2
                    text = cls.habit or ("Left." if img[:, :w].mean() > img[:, w:].mean() else "Right.")
                data = json.dumps({"choices": [{"message": {"content": text}}]} if code == 200 else {"error": "no such model"}).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        cls.addClassCleanup(server.server_close)
        cls.addClassCleanup(server.shutdown)
        cls.url = f"http://127.0.0.1:{server.server_port}/v1"
        (cls.td / "few").mkdir()
        for k, h in enumerate((120, 120, 40)):
            img = np.random.default_rng(k).integers(0, 255, (h, 160, 3), np.uint8)
            img[:, :80] //= 3  # bright on the right
            cv2.imwrite(str(cls.td / "few" / f"{k}.jpg"), img)

    def cfg(self, *sets):
        path = self.td / "d.yaml"
        path.write_text(f"source: {{type: folder, root: {self.td / 'few'}}}\nlabels: photos\nwork: {self.td / 'dwork'}\nvlm: {{url: '{self.url}', workers: 2}}\n", encoding="utf-8")
        return cli.load_config(path, sets)

    def test_images_are_described_once(self):
        shutil.rmtree(self.td / "dwork", ignore_errors=True)
        r = B.describe_images(self.cfg())
        self.assertEqual((r["images"], r["new"], r["with_make"], r["with_colour"]), (3, 3, 2, 3))  # the 40 px image gets no model
        path = self.td / "dwork" / "attributes.jsonl"
        self.assertEqual(D.read_attributes(path)["0.jpg"]["model"], "208")
        n = len(self.seen)
        path.write_text(path.read_text()[:-30])  # the run was killed while writing the last line
        r = B.describe_images(self.cfg())
        self.assertEqual((r["new"], len(self.seen) - n), (1, 5))  # 3 votes, and the wheels in the picture and its mirror image
        self.assertEqual(len(D.read_attributes(path)), 3)
        self.assertIn("json_schema", self.seen[0]["response_format"]["type"])

    def test_left_or_right_is_checked_with_the_mirror_image(self):
        client, img = D.Client(self.cfg()["vlm"]), cv2.imread(str(self.td / "few" / "0.jpg"))
        with mock.patch.object(type(self), "habit", None), mock.patch.object(type(self), "end", "front"):  # the answers always say "nose left"
            self.assertEqual([client.describe(v)["azimuth"] for v in (img, img[:, ::-1])], [45.0, -45.0])
            type(self).end = "rear"  # now the far wheel is the front wheel
            self.assertEqual([client.describe(v)["azimuth"] for v in (img, img[:, ::-1])], [-135.0, 135.0])
            for type(self).habit in ("left", "I cannot tell", "left or right"):
                self.assertIsNone(client.describe(img)["azimuth"])

    def test_pictures_stay_here_unless_allowed(self):
        with self.assertRaisesRegex(SystemExit, "allow_remote"):
            D.Client({**self.cfg()["vlm"], "url": "https://8.8.8.8/v1"})
        D.Client({**self.cfg()["vlm"], "url": "https://8.8.8.8/v1", "allow_remote": True})
        self.assertTrue(D.is_local("http://10.1.2.3:8000/v1"))

    def test_server_errors_are_explained(self):
        with self.assertRaisesRegex(SystemExit, "answered 400"):
            D.Client(self.cfg("vlm.model=missing")["vlm"]).describe(np.zeros((90, 90, 3), np.uint8))
        with self.assertRaisesRegex(SystemExit, "Is the model server running"):
            D.Client({**self.cfg()["vlm"], "url": "http://127.0.0.1:9/v1"}).describe(np.zeros((90, 90, 3), np.uint8))


class VerdictTests(unittest.TestCase):
    def test_second_looks(self):
        s, d, u = L.SAME, L.DIFFERENT, L.UNSURE
        for v, p, want in (([s], .9, (None, True)), ([s, s], .1, (s, False)), ([d], .1, (d, False)), ([d], .9, (None, True)), ([d, d], .9, (d, False)), ([s, d], .5, (None, True)),
                           ([s, d, s], .5, (s, False)), ([s, d, d], .5, (d, False)), ([u], .9, (u, False)), ([s, d, s, d], .5, (u, False)), ([s, d, u], .5, (None, True))):
            self.assertEqual(L.verdict(v, p), want, (v, p))

    def test_lower_bound(self):
        self.assertEqual(L.lower_bound(0, 0), 0)
        self.assertLess(L.lower_bound(20, 20), 0.95)  # 20 right answers do not prove 95 %
        self.assertGreater(L.lower_bound(40, 40), 0.95)
        self.assertLess(L.lower_bound(95, 100), 0.95)


class AutomaticTests(unittest.TestCase):
    """An encoder that is good enough: after enough answers the rest is joined without a person."""

    def setUp(self):
        rng = np.random.default_rng(0)
        mean = G.unit(rng.normal(size=(150, 64)))
        self.truth = np.repeat(np.arange(150), 3)
        feat = G.unit(mean[self.truth] + 0.05 * rng.normal(size=(450, 64)))
        self.crops = [Crop(f"{i}.jpg", Path("x"), azimuth=0.0, feat=f) for i, f in enumerate(feat)]

    def votes(self, n):
        out = {}
        for i in range(3 * n):  # photos of the first n vehicles: with each other, and with the next vehicle
            for j in range(i + 1, 3 * n):
                if j - i < 5:
                    same = self.truth[i] == self.truth[j]
                    out[tuple(sorted((f"{i}.jpg", f"{j}.jpg")))] = ["same"] * 2 if same else ["different"]
        return out

    def test_the_rest_is_joined(self):
        photos = L.Photos(self.crops, {})
        self.assertEqual(L.Vehicles(photos, self.votes(4), 0.95).joined_alone, 0)  # 12 right pairs prove nothing
        v = L.Vehicles(photos, self.votes(30), 0.95)
        self.assertGreater(v.joined_alone, 200)
        r = G.pair_scores(v.label, self.truth)
        self.assertGreater(r["precision"], 0.99)
        self.assertGreater(r["recall"], 0.95)

    def test_cannot_tell_teaches_nothing(self):
        photos, votes = L.Photos(self.crops, {}), self.votes(30)
        unsure = {(f"{i}.jpg", f"{i + 1}.jpg"): ["unsure"] for i in range(201, 440, 3)}  # pairs of one vehicle
        a, b = (L.Vehicles(photos, v, 0.95) for v in (votes, {**votes, **unsure}))
        np.testing.assert_allclose(a.score.w, b.score.w)
        self.assertEqual(a.score.answered, b.score.answered)

    def test_a_contradicting_model_is_never_joined_alone(self):
        model = {f"{i}.jpg": {"make": "fiat", "model": "panda" if i % 3 else "punto"} for i in range(450)}
        v = L.Vehicles(L.Photos(self.crops, model), self.votes(30), 0.95)
        for i in range(90, 450, 3):
            self.assertNotEqual(v.label[i], v.label[i + 1])


class PhotoTests(Base):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.truth, cls.looks = H.make_photos(cls.td / "photos", cls.td / "work", vehicles=48, seed=3)
        path = cls.td / "photos.yaml"
        path.write_text(f"source: {{type: folder, root: {cls.td / 'photos'}, pattern: '(?P<photo>img\\d+)_'}}\nlabels: photos\nwork: {cls.td / 'work'}\nout_dir: {cls.td / 'set'}\n"
                        "encoder: internal_dataset.tests.helpers:photo_encode\nphotos: {screens: 40, min_images: 1}\nviews: {min_dist: 0.05}\n", encoding="utf-8")
        cls.path, cls.cfg = path, cli.load_config(path)
        cls.photos, cls.attr = B.load_photos(cls.cfg)
        cls.answers, cls.known = 0, []
        for page in range(1, 9):
            known, screens = Q.ask(cls.photos, cls.attr, cls.td / "work", cls.cfg, B.read_crop, write=page == 1)
            cls.known.append(known)
            if page == 1:
                cls.html = Path(known["next_page"]).read_text(encoding="utf-8")
            if known["same_pairs_probably_left"] == 0 and not known["need_another_look"]:
                break
            cls.answers += H.person(screens, cls.photos, cls.truth, cls.td / "work" / "answers" / f"page_{page:03d}.csv", 0.01, page)
        cls.summary = B.build(cls.cfg)
        cls.vehicles, cls.crops = rows(cls.td / "set" / "vehicles.csv"), rows(cls.td / "set" / "crops.csv")

    def true(self, uid):
        return self.truth[uid]["vehicle"]

    def test_few_questions_find_the_vehicles(self):
        v = L.Vehicles(self.photos, L.read_answers(self.td / "work" / "answers")[0], 0.95)
        r = G.pair_scores(v.label, [self.true(c.uid) for c in self.photos.crops])
        self.assertGreater(r["precision"], 0.95)
        self.assertGreater(r["recall"], 0.8)
        n = len(self.photos.crops)
        self.assertLess(self.answers, 0.2 * n * (n - 1) / 2)
        self.assertGreater(self.known[1]["same_pairs_probably_left"], self.known[-1]["same_pairs_probably_left"])

    def test_page(self):
        self.assertNotIn("__DATA__", self.html)
        self.assertNotIn("http://", self.html.replace("http://www.w3.org", ""))
        self.assertIn("data:image/jpeg;base64,", self.html)
        self.assertIn("page_001", self.html)

    def test_vehicles_of_one_photo_are_never_joined(self):
        photo = defaultdict(list)
        for r in self.crops:
            photo[r["uid"].split("_")[0]].append(r["pid"])
        self.assertTrue(any(len(p) > 1 for p in photo.values()))
        self.assertTrue(all(len(set(p)) == len(p) for p in photo.values()))

    def test_validation_has_other_models_than_training(self):
        models = {s: {(r["make"], r["model"]) for r in self.vehicles if r["split"] == s and r["model"]} for s in ("train", "val")}
        self.assertTrue(models["train"] and models["val"])
        self.assertFalse(models["train"] & models["val"])
        self.assertLess(np.mean([r["split"] == "val" for r in self.vehicles]), 0.35)
        self.assertFalse({r["gid"] for r in self.vehicles if r["split"] == "train"} & {r["gid"] for r in self.vehicles if r["split"] == "val"})

    def test_only_proven_lookalikes_meet(self):
        """Two vehicles of one group and one set: the answers must say that they are different."""
        uids, wrong, n = defaultdict(list), 0, 0
        for r in self.crops:
            uids[r["pid"]].append(r["uid"])
        v = L.Vehicles(self.photos, L.read_answers(self.td / "work" / "answers")[0], 0.95)
        at = {r["pid"]: self.photos.index[uids[r["pid"]][0]] for r in self.vehicles}
        for a, r in enumerate(self.vehicles):
            for q in self.vehicles[a + 1:]:
                if (r["gid"], r["video"]) == (q["gid"], q["video"]):
                    n += 1
                    self.assertTrue(v.different(at[r["pid"]], at[q["pid"]]))
                    wrong += self.true(uids[r["pid"]][0]) == self.true(uids[q["pid"]][0])
        self.assertGreater(n, 5)
        self.assertLessEqual(wrong, 0.05 * n)

    def test_readable_names(self):
        named = [r for r in self.vehicles if r["model"]]
        self.assertGreater(len(named), 0.6 * len(self.vehicles))
        r = named[0]
        self.assertEqual(r["name"], f"{r['colour']}_{r['make']}_{r['model']}_2015-2020_{int(r['pid']):04d}")
        of = {r["pid"]: r["uid"] for r in self.crops}
        right = [self.looks[self.true(of[r["pid"]])]["model"] == (r["make"], r["model"]) for r in named]
        self.assertGreater(np.mean(right), 0.85)

    def test_a_name_called_wrong_leaves_the_vehicle(self):
        right = [r for r in self.vehicles if r["model"] and int(r["n_crops"]) > 1]
        uid = {r["pid"]: r["uid"] for r in self.crops}[right[0]["pid"]]
        self.assertTrue(self.attr[uid]["make"])
        path = self.td / "work" / "answers" / "names.csv"
        path.write_text(f'uid_a,uid_b,answer\n"{uid}","#model",wrong\n', encoding="utf-8")
        try:
            cfg = cli.load_config(self.path, [f"out_dir={self.td / 'renamed'}", "sheets=false"])
            B.build(cfg)
            self.assertEqual(Q.ask(*B.load_photos(cfg), self.td / "work", cfg, B.read_crop, write=False)[0]["model_names"], {"checked": 1, "right": 0.0})
        finally:
            path.unlink()
        new = {r["uid"]: r["pid"] for r in rows(self.td / "renamed" / "crops.csv")}[uid]
        r = next(r for r in rows(self.td / "renamed" / "vehicles.csv") if r["pid"] == new)
        self.assertEqual((r["make"], r["model"], r["years"]), ("", "", ""))
        self.assertTrue(r["name"].startswith(f"{r['colour']}_unknown"))

    def test_contradicting_answers(self):
        crops = self.photos.crops[:3]
        photos = L.Photos(crops, self.attr)
        photos.apart = set()
        a, b, c = (tuple(sorted(p)) for p in ((crops[0].uid, crops[1].uid), (crops[1].uid, crops[2].uid), (crops[0].uid, crops[2].uid)))
        v = L.Vehicles(photos, {a: ["same"] * 2, b: ["same"] * 2, c: ["different"] * 2}, 0.95)
        self.assertEqual(len(v.again), 3)  # all three are shown once more
        v = L.Vehicles(photos, {a: ["same"] * 3, b: ["same"] * 3, c: ["different"] * 3}, 0.95)
        self.assertEqual((len(v.again), len(v.conflicts)), (0, 1))

    def test_commands(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cli.main(["ask", "--config", str(self.path)])
        self.assertIn("same_pairs_probably_left", json.loads(out.getvalue()))
        with self.assertRaisesRegex(SystemExit, "synth.generator"):
            cli.main(["synth", "--config", str(self.path)])

    def test_training_reads_it(self):
        from distill.internal import InternalDataset, LookalikeSampler
        ds = InternalDataset(self.td / "set", "train")
        place = {r["pid"]: (r["gid"], r["video"]) for r in ds.rows}
        for _, batch in zip(range(30), LookalikeSampler(ds, 6, 4)):
            seen = {}
            for pid in {ds.pids[i] for i in batch}:
                gid, video = place[pid]
                self.assertEqual(seen.setdefault(gid, video), video)


def right_view(img, turn, azimuth):
    """The true other side of the vehicle that comes closest to the image: a perfect generator."""
    f = G.unit(H.photo_encode([img]))[0]
    v = max(LOOKS.values(), key=lambda q: float(f @ q["f"]) if q["azimuth"] is not None and abs(q["azimuth"] - azimuth) < 1 else -1)
    canvas = np.full((240, 420, 3), 255, np.uint8)
    out = H.draw_photo(v, azimuth + turn, np.random.default_rng(0))
    canvas[40:40 + out.shape[0], 30:30 + out.shape[1]] = out
    return canvas


def unchanged(img, turn, azimuth):
    return img


def repainted(img, turn, azimuth):
    return cv2.cvtColor(255 - cv2.cvtColor(right_view(img, turn, azimuth), cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)


def invented(img, turn, azimuth):
    """The right model, paint and side with the marks of somebody else."""
    f = G.unit(H.photo_encode([img]))[0]
    v = max(LOOKS.values(), key=lambda q: float(f @ q["f"]) if q["azimuth"] is not None and abs(q["azimuth"] - azimuth) < 1 else -1)
    return H.draw_photo({**v, "mark": 255 - v["mark"]}, azimuth + turn, np.random.default_rng(0))


class Generated(Base):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        # an annotated photo set: one folder per vehicle, 1 or 3 photos
        rng, cls.looks, lines = np.random.default_rng(5), {}, []
        for k in range(40):
            v = {"shape": 1.2 + 0.35 * (k % 4), "paint": list(H.PAINT)[k % 5], "mark": rng.integers(0, 256, (2, 3))}
            (cls.td / "ids" / f"car{k}").mkdir(parents=True)
            for m, side in enumerate(rng.permutation(8)[: 1 if k % 4 == 0 else 4]):
                cv2.imwrite(str(cls.td / "ids" / f"car{k}" / f"{m}.png"), H.draw_photo(v, 45.0 * side, rng))
                lines.append({"uid": f"car{k}/{m}.png", "make": "peugeot", "model": str(200 + k % 4), "model_agreement": 1.0, "years": None, "marks": [],
                              "colour": list(H.PAINT)[k % 5], "azimuth": (45.0 * side + 180) % 360 - 180})
            cls.looks[f"car{k}"] = v
        (cls.td / "swork").mkdir()
        (cls.td / "swork" / "attributes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines))

    def build(self, name, *sets):
        path = self.td / f"{name}.yaml"
        path.write_text(f"source: {{type: folder, root: {self.td / 'ids'}, pattern: '(?P<vehicle>[^/]+)/'}}\nwork: {self.td / 'swork'}\nout_dir: {self.td / name}\n"
                        "encoder: internal_dataset.tests.helpers:photo_encode\nviews: {min_crops: 1, min_dist: 0.05}\ngroups: {lookalike_cos: 0.9}\nselect: {val_frac: 0.0}\nsheets: false\n", encoding="utf-8")
        cfg = cli.load_config(path, sets)
        B.build(cfg)
        LOOKS.clear()
        for r in rows(self.td / name / "crops.csv"):
            img = cv2.imread(str(self.td / name / r["file"]))
            LOOKS[r["file"]] = {**self.looks[r["uid"].split("/")[0]], "azimuth": float(r["azimuth"]) if r["azimuth"] else None, "f": G.unit(H.photo_encode([img]))[0]}
        return cfg


class KnownTests(Base):
    """The folder names say which photos are one vehicle, with the default settings: 24 vehicles with 2 to 4 photos."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        rng, lines, cls.n = np.random.default_rng(5), [], 0
        for k in range(24):
            v = {"paint": list(H.PAINT)[k // 2 % 5], "shape": 1.7, "mark": rng.integers(0, 256, (2, 3))}
            (cls.td / "ids" / f"car_{k:02d}").mkdir(parents=True)
            for m in range(2 + k % 3):  # every second vehicle is seen from one side only
                az = 45.0 if k % 2 else 45.0 + 90 * m
                cv2.imwrite(str(cls.td / "ids" / f"car_{k:02d}" / f"{m}.png"), H.draw_photo(v, az + 9 * m, rng))  # described in steps of 45 degrees
                lines.append({"uid": f"car_{k:02d}/{m}.png", "make": "peugeot", "model": str(200 + k // 2 % 8), "model_agreement": 1.0, "years": [2015, 2020],
                              "colour": v["paint"], "azimuth": (az + 180) % 360 - 180, "marks": []})
                cls.n += 1
        (cls.td / "work").mkdir()
        (cls.td / "work" / "attributes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines))

    def config(self, name, pattern="(?P<vehicle>car_[^/]+)/", *sets):
        path = self.td / f"{name}.yaml"
        path.write_text(f"source: {{type: folder, root: {self.td / 'ids'}, pattern: '{pattern}'}}\nlabels: photos\nwork: {self.td / 'work'}\n"
                        f"out_dir: {self.td / name}\nencoder: internal_dataset.tests.helpers:photo_encode\nsheets: false\n", encoding="utf-8")
        return cli.load_config(path, sets)

    def test_no_vehicle_is_lost_and_nobody_is_asked(self):
        cfg = self.config("set")
        s = B.build(cfg)
        self.assertEqual((s["vehicles"], s["crops"], s["lookalikes_nobody_told_apart"]), (24, self.n, 0))
        self.assertTrue(0 < s["val_vehicles"] < 10)
        name = defaultdict(set)
        for r in rows(self.td / "set" / "crops.csv"):
            name[r["pid"]].add(r["uid"].split("/")[0])
        self.assertTrue(all(len(v) == 1 for v in name.values()))
        self.assertEqual(len(set.union(*name.values())), 24)
        models = {sp: {r["model"] for r in rows(self.td / "set" / "vehicles.csv") if r["split"] == sp} for sp in ("train", "val")}
        self.assertFalse(models["train"] & models["val"])
        self.assertEqual(Q.ask(*B.load_photos(cfg), self.td / "work", cfg, B.read_crop, write=False)[1], [])

    def test_only_some_are_known(self):
        cfg = self.config("some", "(?P<vehicle>car_[01][0-9])?")  # car_20 to car_23 have to be asked
        photos, _ = B.load_photos(cfg)
        v = L.Vehicles(photos, {}, 0.95)
        kept = [m for m in v.members.values() if len(m) > 1]
        self.assertEqual((len(kept), sum(len(m) == 1 for m in v.members.values())), (20, sum(c.vehicle is None for c in photos.crops)))
        pairs = [(photos.crops[i].vehicle, photos.crops[j].vehicle) for _, i, j in Q.open_pairs(v, {}).values()]
        self.assertTrue(pairs and all(a is None or b is None for a, b in pairs))
        new = next(i for i, c in enumerate(photos.crops) if c.vehicle is None)
        a, b = (next(i for i, c in enumerate(photos.crops) if c.vehicle == n) for n in ("car_00", "car_01"))
        uid = [photos.crops[i].uid for i in (a, b, new)]
        v = L.Vehicles(photos, {tuple(sorted((uid[0], uid[2]))): ["same", "same"], tuple(sorted((uid[1], uid[2]))): ["same", "same"]}, 0.95)
        self.assertTrue(v.different(a, b))  # one wrong answer does not join two known vehicles
        self.assertNotEqual(v.find(a), v.find(b))
        self.assertIn(v.find(new), (v.find(a), v.find(b)))


class GeneratorTests(unittest.TestCase):
    """qwen_edit with a stand-in for the pipeline: the real one needs a GPU."""

    def test_qwen_edit(self):
        from PIL import Image

        from internal_dataset import generators as Gen
        calls = []

        def pipe(**kw):
            calls.append(kw)
            return mock.Mock(images=[kw["image"][0]])

        img = np.zeros((60, 120, 3), np.uint8)
        img[:] = (200, 30, 10)
        with mock.patch.object(Gen, "_pipe", lambda: pipe):
            out = cut_out(Gen.qwen_edit(img, 45, 0.0))
            self.assertIsInstance(calls[0]["image"][0], Image.Image)
            self.assertAlmostEqual(out.shape[1] / out.shape[0], 2, delta=0.05)  # the border is gone again
            self.assertEqual(out[5, 5].tolist(), [200, 30, 10])  # BGR in, BGR out
            self.assertIsNone(Gen.qwen_edit(img, 45, None))
            with self.assertRaisesRegex(SystemExit, "steps of 45"):
                Gen.qwen_edit(img, 30, 0.0)
        for az, side in ((0, "front view"), (45, "front-left quarter view"), (-45, "front-right quarter view"), (180, "back view"), (-180, "back view"),
                         (-135, "back-right quarter view"), (90, "left side view")):
            self.assertTrue(Gen.prompt(az).startswith(f"<sks> {side} "), az)


class SynthTests(Generated):
    def test_a_folder_per_vehicle_is_an_annotation(self):
        self.build("plain")
        vs = rows(self.td / "plain" / "vehicles.csv")
        self.assertEqual(len(vs), 40)
        self.assertEqual({r["make"] for r in vs}, {"peugeot"})

    def test_good_views_are_added_and_bad_ones_are_not(self):
        me = __name__
        cfg = self.build("good", f"synth.generator={me}:right_view")
        r = synth(cfg)
        self.assertGreater(r["passed_the_checks"], 0.7)
        self.assertGreater(r["vehicles_with_new_views"], 30)
        crops = rows(self.td / "good" / "crops.csv")
        made = [c for c in crops if c["synthetic"] == "1"]
        self.assertEqual(len(made), r["kept"])
        for c in made:
            real = {q["view"] for q in crops if q["pid"] == c["pid"] and q["synthetic"] == "0"}
            self.assertNotIn(c["view"], real)
            self.assertLess(cv2.imread(str(self.td / "good" / c["file"])).shape[0], 200)  # the empty border of the render is gone
        self.assertTrue((self.td / "good" / "sheets" / "generated_001.jpg").is_file())
        with self.assertRaisesRegex(SystemExit, "already has generated views"):
            synth(cfg)

        from distill.internal import InternalDataset, LookalikeSampler
        ds = InternalDataset(self.td / "good", "train")
        for limit, start, epoch in ((1, 0, 0), (0, 0, 0), (1, 5, 0), (1, 5, 5)):
            s = LookalikeSampler(ds, 6, 4, synthetic_max=limit, synthetic_from=start)
            s.set_epoch(epoch)
            seen = 0
            for _, batch in zip(range(20), s):
                self.assertEqual(len(batch), 24)
                for a in range(0, 24, 4):
                    part = batch[a:a + 4]
                    n, real = sum(ds.rows[i]["synthetic"] for i in part), sum(not ds.rows[i]["synthetic"] for i in s.images[ds.pids[part[0]]])
                    self.assertLessEqual(n, 0 if limit == 0 or epoch < start else 1 if real > 1 else 3)
                    seen += n
            self.assertEqual(seen > 0, limit > 0 and epoch >= start)


    def test_the_check(self):
        sharp, me = "encoder=internal_dataset.tests.helpers:toy_encode", __name__  # sees the marks of the single vehicle, photo_encode hardly does
        for name, encoder, low, high in (("right_view", sharp, 0.7, 1), ("invented", sharp, 0, 0.2), ("repainted", None, 0, 0.35), ("unchanged", sharp, 0, 0.05)):
            r = synth(self.build(f"{name}_2", f"synth.generator={me}:{name}", *([encoder] if encoder else [])))
            self.assertTrue(low <= r["passed_the_checks"] <= high, (name, r))
            self.assertEqual(r["real_photos_nearest_to_their_own_vehicle"] > 0.5, encoder is not None)
        root = self.td / "right_view_2"
        gone = next(c for c in rows(root / "crops.csv") if c["synthetic"] == "1")
        n = len(read_dataset(root, "train"))
        (root / gone["file"]).unlink()  # how a person drops a wrong view
        self.assertEqual(len(read_dataset(root, "train")), n - 1)

    def test_the_side_of_a_generated_view_is_looked_at(self):
        said = {"make": None, "model": None, "azimuth": 0.0}
        with mock.patch.object(D, "Client") as client:
            client.return_value.describe.side_effect = lambda img: dict(said)
            r = synth(self.build("side", f"synth.generator={__name__}:right_view", "synth.check_views=true"))
            self.assertGreater(r["dropped"]["wrong_side"], 4 * r["kept"])  # it always sees the front
            said.update(make="fiat", model="panda")
            r = synth(self.build("model", f"synth.generator={__name__}:right_view", "synth.check_views=true"))
            self.assertEqual(r["kept"], 0)
            self.assertGreater(r["dropped"]["another_model"], 50)

    def test_views_from_another_tool(self):
        cfg = self.build("other", f"synth.generator=folder:{self.td / 'renders'}", "synth.turns=[45]")
        first = rows(self.td / "other" / "crops.csv")[0]
        folder = self.td / "renders" / Path(first["file"]).stem
        folder.mkdir(parents=True)
        cv2.imwrite(str(folder / "+45.png"), right_view(cv2.imread(str(self.td / "other" / first["file"])), 45, float(first["azimuth"])))
        r = synth(cfg)
        self.assertEqual((r["generated"], r["kept"]), (1, 1))

    def test_cut_out_leaves_photos_alone(self):
        img = np.random.default_rng(0).integers(0, 255, (60, 80, 3), np.uint8)
        self.assertEqual(cut_out(img).shape, img.shape)

    def test_generated_views_never_reach_validation(self):
        cfg = self.build("val", "synth.generator=internal_dataset.tests.test_photos:right_view")
        synth(cfg)
        path = self.td / "val" / "crops.csv"
        path.write_text(path.read_text().replace(",train,", ",val,"))
        vs = self.td / "val" / "vehicles.csv"
        vs.write_text(vs.read_text().replace(",train,", ",val,"))
        self.assertFalse(any(r["synthetic"] for r in read_dataset(self.td / "val", "val")))

    def test_too_few_real_pairs(self):
        cfg = self.build("few", "synth.generator=internal_dataset.tests.test_photos:right_view")
        path = self.td / "few" / "crops.csv"
        lines = path.read_text().splitlines()
        path.write_text("\n".join(lines[:4]) + "\n")
        with self.assertRaisesRegex(SystemExit, "30 are needed"):
            synth(cfg)


if __name__ == "__main__":
    unittest.main()
