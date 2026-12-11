import copy
import unittest

from dataset_generator.pipeline import _decide, REASON_STEP
from dataset_generator.__main__ import load_config
from . import helpers as H


def rec(**kw):
    r = {"track_id": 1, "label": "car", "class": "car", "frame": 0, "x": 100.0, "y": 100.0, "w": 60.0,
         "h": 40.0, "occluded_annot": False, "visible": True, "cut": False, "pos": (0.0, 0.0), "dist": 20.0,
         "overlap": None}
    r.update(kw)
    return r


class Ann:
    ignore_boxes = {}


def cfg(**geo):
    import yaml
    with open(H.CONFIG, encoding="utf-8") as f:
        c = yaml.safe_load(f)
    c["geometry"].update(geo)
    return c


class RemovalTests(unittest.TestCase):
    def test_reasons_in_spec_order(self):
        c = cfg()
        seen = set()
        self.assertEqual(_decide(rec(), Ann, c, 100, seen), None)
        self.assertEqual(_decide(rec(visible=False), Ann, c, 100, set()), ("not_visible", 2))
        self.assertEqual(_decide(rec(w=20), Ann, c, 100, set()), ("too_small", 2))
        self.assertEqual(_decide(rec(cut=True), Ann, c, 100, set()), ("cut_by_edge", 3))
        self.assertEqual(_decide(rec(dist=None, pos=None), Ann, c, 100, set()), ("no_3d_position", 3))
        self.assertEqual(_decide(rec(**{"class": None}), Ann, c, 100, set()), ("wrong_class", 5))
        self.assertEqual(_decide(rec(**{"class": "motorbike"}), Ann, c, 100, set()), ("wrong_class", 5))
        self.assertEqual(_decide(rec(dist=60.0), Ann, c, 100, set()), ("outside_zone", 5))
        self.assertEqual(_decide(rec(frame=100), Ann, c, 100, set()), ("frame_not_in_video", 2))
        s = set()
        self.assertIsNone(_decide(rec(), Ann, c, 100, s))
        self.assertEqual(_decide(rec(), Ann, c, 100, s), ("duplicate_box", 2))

    def test_keep_unreliable_keeps_cut_boxes(self):
        c = cfg(cut_by_edge_action="keep_unreliable")
        self.assertIsNone(_decide(rec(cut=True), Ann, c, 100, set()))

    def test_ignore_zone_by_centre(self):
        class A:
            ignore_boxes = {0: [{"x": 90, "y": 90, "w": 200, "h": 200}]}
        self.assertEqual(_decide(rec(), A, cfg(), 100, set()), ("ignore_zone", 2))

    def test_every_reason_has_a_step(self):
        for reason, step in REASON_STEP.items():
            self.assertIn(step, (1, 2, 3, 5), reason)

    def test_config_switches_validate(self):
        import tempfile, yaml, pathlib
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "c.yaml"
            c = cfg()
            c["geometry"]["ground_convention"] = "bogus"
            p.write_text(yaml.safe_dump(c))
            with self.assertRaises(SystemExit):
                load_config(p, {})


if __name__ == "__main__":
    unittest.main()
