"""Stage 2 evaluation: embedding cache, known-answer top-1, Kalman gate, pair AUC against brute force, end to end."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from problem_extractor.inputs import load_config
from problem_extractor.pipeline import run as run_pipeline
from problem_extractor.reid_problem import (SCOPE_NO_CROP, SCOPE_NO_ID, Crop, embed, evaluate_events, pair_table,
                                            query_of, query_score, run, summarise, tar_at_far)
from reid_eval.metrics import exact_auc

from . import helpers as H


def colour_hist(images):
    """Deterministic dummy encoder: 4x4x4 BGR colour histogram (64-d). For the pipeline only, not a re-ID model."""
    out = []
    for img in images:
        idx = (img // 64).reshape(-1, 3).astype(np.int64) @ np.array([16, 4, 1])
        out.append(np.bincount(idx, minlength=64).astype(np.float32) / max(len(idx), 1))
    return np.asarray(out, dtype=np.float32)


def crop(uid, pid, track, kind, identity, bbox=(0.0, 0.0, 50.0, 60.0), kalman=None, lost=False, n_visible=None,
         offset=0):
    """Crop at frame 10 (offset 0, at T); the crop's own identity equals the track identity unless given otherwise."""
    return Crop(uid, Path(uid), pid, track, kind, identity, 10, bbox, kalman, lost, n_visible, offset, identity)


class EmbeddingCacheTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="probex_emb_"))
        self.crops = []
        for i in range(3):
            p = self.tmp / f"c{i}.jpg"
            cv2.imwrite(str(p), np.full((224, 224, 3), 60 * i, np.uint8))
            self.crops.append(Crop(f"v/crops/{i}.jpg", p, "p", f"t{i}", "history", "1", i, (0, 0, 1, 1), None, False, None))

    def test_cache_keys_are_the_crop_uids_and_are_reused(self):
        cache = self.tmp / "embeddings.npz"
        calls = []

        def enc(imgs):
            calls.append(len(imgs))
            return colour_hist(imgs)

        emb = embed(self.crops, enc, cache, batch=2)
        self.assertEqual(sorted(emb), sorted(c.uid for c in self.crops))
        with np.load(cache) as z:
            self.assertEqual(sorted(z["keys"].tolist()), sorted(c.uid for c in self.crops))
            self.assertEqual(z["emb"].shape, (3, 64))
        self.assertEqual(calls, [2, 1])

        def must_not_run(imgs):
            raise AssertionError("encoder called for cached crops")

        again = embed(self.crops, must_not_run, cache)
        for c in self.crops:
            np.testing.assert_allclose(again[c.uid], emb[c.uid])

    def test_only_missing_crops_are_encoded(self):
        cache = self.tmp / "partial.npz"
        embed(self.crops[:1], colour_hist, cache)
        calls = []
        embed(self.crops, lambda imgs: calls.append(len(imgs)) or colour_hist(imgs), cache)
        self.assertEqual(calls, [2])


    def test_cache_refuses_another_encoder_or_dataset(self):
        cache = self.tmp / "keyed.npz"
        embed(self.crops, colour_hist, cache, key='{"encoder": "a", "dataset": "d"}')
        with self.assertRaisesRegex(ValueError, "was made for"):
            embed(self.crops, colour_hist, cache, key='{"encoder": "b", "dataset": "d"}')
        with self.assertRaisesRegex(ValueError, "was made for"):
            embed(self.crops, colour_hist, cache, key='{"encoder": "a", "dataset": "other"}')
        self.assertFalse((self.tmp / "keyed.tmp.npz").exists())   # no temp file left behind


class EventMetricTest(unittest.TestCase):
    def test_mean_score_normalises_each_crop_then_the_mean(self):
        q = np.array([[2.0, 0.0], [0.0, 1.0]])                  # different norms
        self.assertAlmostEqual(query_score(q, np.array([1.0, 1.0]), "mean"), 1.0, places=12)
        self.assertAlmostEqual(query_score(q, np.array([1.0, 1.0]), "max"), np.sqrt(0.5), places=12)

    def test_multi_crop_query_where_mean_and_max_disagree(self):
        crops = [crop("h1", "p", "H", "history", "1"), crop("h2", "p", "H", "history", "1"),
                 crop("a", "p", "A", "candidate", "1"), crop("b", "p", "B", "candidate", "2")]
        emb = {"h1": np.array([1.0, 0.0]), "h2": np.array([0.0, 1.0]), "a": np.array([1.0, 0.0]),
               "b": np.array([1.0, 1.0])}
        row = evaluate_events(crops, emb, 100)[0]
        self.assertFalse(row["top1_mean_ungated"])   # mean direction is (1,1): B wins
        self.assertTrue(row["top1_max_ungated"])     # best single crop matches A exactly

    def test_gate_leaving_no_candidate_is_a_miss(self):
        kal = (100.0, 100.0, 50.0, 60.0)
        crops = [crop("h1", "p", "H", "history", "1", kalman=kal),
                 crop("pos", "p", "P", "candidate", "1", bbox=(900.0, 900.0, 50.0, 60.0)),
                 crop("neg", "p", "N", "candidate", "2", bbox=(900.0, 700.0, 50.0, 60.0))]
        emb = {"h1": np.array([1.0, 0, 0]), "pos": np.array([1.0, 0, 0]), "neg": np.array([0, 1.0, 0])}
        row = evaluate_events(crops, emb, 100)[0]
        self.assertTrue(row["positive_present"])
        self.assertFalse(row["top1_mean_gated"])
        self.assertFalse(row["top3_mean_gated"])
        s = summarise([row], [])
        self.assertEqual((s["top1"]["mean_ungated"], s["top1"]["mean_gated"]), (1.0, 0.0))  # counted in the denominator

    def test_top1_known_answer(self):
        # query identity 1; candidate A (identity 1) is the closest to the query, candidate B (identity 2) is not
        crops = [crop("h1", "p", "H", "history", "1"), crop("ca", "p", "A", "candidate", "1"),
                 crop("cb", "p", "B", "candidate", "2")]
        emb = {"h1": np.array([1.0, 0, 0]), "ca": np.array([0.9, 0.1, 0]), "cb": np.array([0, 1.0, 0])}
        row = evaluate_events(crops, emb, 100)[0]
        self.assertTrue(row["positive_present"])
        self.assertTrue(row["top1_mean_ungated"])
        self.assertTrue(row["top3_max_ungated"])
        # now the wrong candidate is the closest one: top-1 wrong, but the positive is still in the top 3
        emb["cb"] = np.array([1.0, 0, 0])
        row = evaluate_events(crops, emb, 100)[0]
        self.assertFalse(row["top1_mean_ungated"])
        self.assertTrue(row["top3_mean_ungated"])

    def test_no_positive_is_flagged(self):
        crops = [crop("h1", "p", "H", "history", "1"), crop("cb", "p", "B", "candidate", "2")]
        row = evaluate_events(crops, {"h1": np.ones(3), "cb": np.ones(3)}, 100)[0]
        self.assertFalse(row["positive_present"])

    def test_kalman_gate_removes_a_far_candidate(self):
        kal = (100.0, 100.0, 50.0, 60.0)                         # centre (125, 130)
        crops = [crop("h1", "p", "H", "history", "1", kalman=kal),
                 crop("far", "p", "F", "candidate", "1", bbox=(900.0, 900.0, 50.0, 60.0)),   # the positive, far away
                 crop("near", "p", "N", "candidate", "2", bbox=(120.0, 120.0, 50.0, 60.0))]
        emb = {"h1": np.array([1.0, 0, 0]), "far": np.array([1.0, 0, 0]), "near": np.array([0.5, 0.5, 0])}
        row = evaluate_events(crops, emb, 100)[0]
        self.assertTrue(row["top1_mean_ungated"])
        self.assertFalse(row["top1_mean_gated"])                 # the far candidate is outside the radius
        self.assertTrue(row["top1_mean_ungated"] != row["top1_mean_gated"])
        no_kalman = [crop("h1", "p", "H", "history", "1")] + crops[1:]
        row = evaluate_events(no_kalman, emb, 100)[0]            # null kalman box: ungated
        self.assertEqual(row["top1_mean_gated"], row["top1_mean_ungated"])


class PairAucTest(unittest.TestCase):
    def test_pairs_stay_inside_their_problem(self):
        rng = np.random.default_rng(1)
        crops, emb = [], {}
        for pid in ("p1", "p2"):
            for k in range(2):
                uid = f"{pid}_h{k}"
                crops.append(crop(uid, pid, f"{pid}H", "history", "1"))
                emb[uid] = rng.normal(size=4)
            for k, ident in enumerate(("1", "2", "1")):
                uid = f"{pid}_c{k}"
                crops.append(crop(uid, pid, f"{pid}C{k}", "candidate", ident))
                emb[uid] = rng.normal(size=4)
        pooled = pair_table(crops, emb)
        per_problem = []
        for pid in ("p1", "p2"):
            per_problem += pair_table([c for c in crops if c.problem_id == pid], emb)
        self.assertEqual(len(pooled), 2 * (2 * 3))         # 2 problems x (2 history crops x 3 candidates)
        self.assertEqual(sorted(pooled), sorted(per_problem))  # no cross-problem pair anywhere


    def test_auc_matches_brute_force_count(self):
        rng = np.random.default_rng(0)
        crops, emb = [], {}
        for ident, n in (("1", 4), ("2", 4)):                  # history: one track per identity in one problem
            for k in range(3):
                uid = f"h{ident}_{k}"
                crops.append(crop(uid, "p", f"H{ident}", "history", ident))
                emb[uid] = rng.normal(size=8)
        for k in range(6):                                     # candidates with both identities
            uid = f"c{k}"
            crops.append(crop(uid, "p", f"C{k}", "candidate", "1" if k % 2 else "2"))
            emb[uid] = rng.normal(size=8)
        pairs = pair_table(crops, emb)
        pos = [s for p, s, _ in pairs if p]
        neg = [s for p, s, _ in pairs if not p]
        brute = sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))
        self.assertAlmostEqual(exact_auc(pos, neg), brute, places=12)
        self.assertAlmostEqual(summarise([], pairs)["pairs"]["auc"], brute, places=12)

    def test_tar_needs_at_least_100_negatives(self):
        self.assertIsNone(tar_at_far(np.array([1.0]), np.zeros(99)))
        self.assertEqual(tar_at_far(np.array([1.0, 0.0]), np.zeros(100))["tar"], 0.5)

    def test_tar_at_far_1pct_with_spread_scores(self):
        neg = np.arange(100) / 100.0                 # 0.00 .. 0.99
        r = tar_at_far(np.array([0.995, 0.5, 0.985]), neg)
        # 1 negative (0.99) may score above the threshold 0.98: FAR 1%; positives above 0.98: 0.995 and 0.985
        self.assertAlmostEqual(r["far_achieved"], 0.01)
        self.assertAlmostEqual(r["tar"], 2 / 3)
        self.assertIsNone(tar_at_far(np.array([0.9]), np.arange(99) / 99.0))

    def test_empty_dataset_is_a_clear_error(self):
        tmp = Path(tempfile.mkdtemp(prefix="probex_empty_"))
        try:
            (tmp / "videos").mkdir()
            with self.assertRaisesRegex(SystemExit, "no crops"):
                run(tmp, colour_hist, tmp / "out")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


    def test_changed_meta_json_refuses_the_old_cache(self):
        tmp = Path(tempfile.mkdtemp(prefix="probex_stale_"))
        try:
            paths = H.make_fixture(tmp / "fx")
            out = tmp / "out"
            cfg = H.write_config(tmp / "cfg.yaml", paths, out, dataset_version=2)
            run_pipeline(load_config(cfg), cfg)
            dataset = out / "problem_set_v2"
            reid_out = tmp / "reid"
            run(dataset, colour_hist, reid_out, encoder_name="colour_hist")
            meta_file = dataset / "videos" / H.VID / "meta.json"
            meta_file.write_bytes(meta_file.read_bytes() + b" ")  # same dataset path, one byte changed
            with self.assertRaisesRegex(ValueError, "was made for"):
                run(dataset, colour_hist, reid_out, encoder_name="colour_hist")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class Expected787Test(unittest.TestCase):
    """Reproducibility of the 787 run (dummy encoder). Needs the problem set made by the pipeline on 787 at
    /tmp/pe_full_out/problem_set_v2; skipped with a message when that folder is absent."""
    DATASET = Path("/tmp/pe_full_out/problem_set_v2")

    def test_787_metrics_match_the_committed_expectation(self):
        if not (self.DATASET / "videos" / "787" / "meta.json").is_file():
            self.skipTest(f"{self.DATASET} not present; rebuild it with the pipeline on example/ + synthetic video")
        exp = json.loads((Path(__file__).parent / "expected_787_colour_hist.json").read_text())
        tmp = Path(tempfile.mkdtemp(prefix="probex_787_"))
        try:
            s = run(self.DATASET, colour_hist, tmp, encoder_name="/tmp/pe_dummy/dummy_hist.py:encode")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        self.assertEqual((s["n_history_tracks"], s["skipped_scope"]), (exp["n_history_tracks"], exp["skipped_scope"]))
        self.assertEqual((s["n_queries"], s["n_valid"], s["skipped_no_positive"]),
                         (exp["n_queries"], exp["n_valid"], exp["skipped_no_positive"]))
        self.assertEqual(s["top1"], exp["top1"])
        self.assertEqual(s["top3"], exp["top3"])
        self.assertEqual((s["pairs"]["n_pos"], s["pairs"]["n_neg"], s["pairs"]["n_excluded"]),
                         (exp["pairs"]["n_pos"], exp["pairs"]["n_neg"], exp["pairs"]["n_excluded"]))
        self.assertAlmostEqual(s["pairs"]["auc"], exp["pairs"]["auc"], places=12)
        self.assertAlmostEqual(s["pairs"]["tar_at_far_1pct"]["tar"], exp["pairs"]["tar_at_far_1pct_tar"], places=12)


class Stage2bRulesTest(unittest.TestCase):
    """Query scope (crops at or before T), query identity by majority, per-crop pair labels with exclusions."""

    def test_crops_after_T_are_not_query_crops_and_no_crop_before_T_is_skipped(self):
        after = [crop("a1", "p", "H", "history", "1", offset=1), crop("a2", "p", "H", "history", "1", offset=2)]
        status, qcrops, qid = query_of(after)
        self.assertEqual((status, qcrops, qid), (SCOPE_NO_CROP, [], None))
        before = [crop("b1", "p", "H", "history", "1", offset=-1)] + after
        status, qcrops, qid = query_of(before)
        self.assertIsNone(status)
        self.assertEqual([c.uid for c in qcrops], ["b1"])

    def test_post_T_crop_does_not_enter_the_query_vector(self):
        # the query track has a crop before T (matches A) and one after T (points at B). Using the pre-T crop only
        # gives A; averaging in the post-T crop would turn the query towards B.
        crops = [crop("pre", "p", "H", "history", "1", offset=-1), crop("post", "p", "H", "history", "1", offset=1),
                 crop("a", "p", "A", "candidate", "1"), crop("b", "p", "B", "candidate", "2")]
        emb = {"pre": np.array([1.0, 0.0]), "post": np.array([0.0, 1.0]), "a": np.array([1.0, 0.0]),
               "b": np.array([0.6, 0.8])}
        row = evaluate_events(crops, emb, 100)[0]
        self.assertEqual(row["n_query_crops"], 1)
        self.assertTrue(row["top1_mean_ungated"])
        self.assertTrue(row["positive_present"])

    def test_pairs_use_only_pre_T_history_crops(self):
        crops = [crop("pre", "p", "H", "history", "1", offset=-1), crop("post", "p", "H", "history", "1", offset=1),
                 crop("a", "p", "A", "candidate", "1"), crop("b", "p", "B", "candidate", "2")]
        emb = {u: np.array([1.0, 0.0]) for u in ("pre", "post", "a", "b")}
        pairs = pair_table(crops, emb)
        self.assertEqual(len(pairs), 2)                       # 1 pre-T crop x 2 candidates
        self.assertEqual(sorted(str(lab) for lab, _, _ in pairs), ["False", "True"])

    def test_query_identity_is_the_majority_of_crop_identities_ties_to_smaller(self):
        def hist(ids):
            return [Crop(f"x{i}", Path("x"), "p", "H", "history", "9", 10 - i, (0, 0, 1, 1), None, False, None, 0, cid)
                    for i, cid in enumerate(ids)]
        self.assertEqual(query_of(hist(["34", "26", "34"]))[2], "34")
        self.assertEqual(query_of(hist(["10", "9"]))[2], "9")          # tie: numeric smaller id, not string order
        self.assertEqual(query_of(hist([None, "7", None]))[2], "7")    # null crops do not vote
        self.assertEqual(query_of(hist([None]))[0], SCOPE_NO_ID)

    def test_pair_labels_are_per_crop_and_nulls_are_excluded(self):
        crops = [crop("h1", "p", "H", "history", "1"),
                 Crop("h2", Path("h2"), "p", "H", "history", "1", 10, (0, 0, 1, 1), None, False, None, 0, None),
                 crop("ca", "p", "A", "candidate", "1"), crop("cb", "p", "B", "candidate", "2"),
                 crop("cn", "p", "N", "candidate", None)]
        emb = {u: np.array([1.0, 0.0]) for u in ("h1", "h2", "ca", "cb", "cn")}
        pairs = pair_table(crops, emb)
        labels = sorted((str(lab) for lab, _, _ in pairs))
        # h1 x (ca True, cb False, cn None); h2 x (ca None, cb None, cn None)
        self.assertEqual(labels, ["False", "None", "None", "None", "None", "True"])
        s = summarise([], pairs)
        self.assertEqual((s["pairs"]["n_pos"], s["pairs"]["n_neg"], s["pairs"]["n_excluded"]), (1, 1, 4))


class EndToEndTest(unittest.TestCase):
    def test_run_on_a_pipeline_problem_set(self):
        tmp = Path(tempfile.mkdtemp(prefix="probex_reid_"))
        try:
            paths = H.make_fixture(tmp / "fx")
            out = tmp / "out"
            cfg = H.write_config(tmp / "cfg.yaml", paths, out, dataset_version=2)
            run_pipeline(load_config(cfg), cfg)
            dataset = out / "problem_set_v2"
            meta = json.loads((dataset / "videos" / H.VID / "meta.json").read_text())
            n_crops = meta["n_crops"]
            s = run(dataset, colour_hist, tmp / "reid", encoder_name="colour_hist")
            self.assertEqual(s["n_queries"], len([t for t in meta["tracks"] if t["kind"] == "history" and t["identity_id"]]))
            # the fixture has no candidate with a query's identity (the only positive would be the query track itself)
            self.assertEqual((s["n_queries"], s["n_valid"]), (5, 0))
            # negatives: swap_1 query crops at or before T=10 (frames 8-10) x c8, and switch_3 query crops at or before
            # T=20 (frames 18-20) x c8 (identity 42 vs 41); every other pair has a null identity and is excluded
            self.assertEqual((s["pairs"]["n_pos"], s["pairs"]["n_neg"]), (0, 6))
            with np.load(tmp / "reid" / "embeddings.npz") as z:
                self.assertEqual(len(z["keys"]), n_crops)
            self.assertTrue((tmp / "reid" / "report.md").read_text().startswith("# Problem re-ID evaluation"))
            lines = (tmp / "reid" / "event_results.csv").read_text().splitlines()
            self.assertEqual(lines[0].split(",")[:5], ["problem_id", "type", "n_query", "n_gallery", "positive_present"])
            self.assertEqual(len(lines) - 1, len({t["problem_id"] for t in meta["tracks"]}))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
