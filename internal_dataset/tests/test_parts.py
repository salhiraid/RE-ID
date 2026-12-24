"""The building blocks one by one."""
from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from internal_dataset import attributes as A
from internal_dataset import groups as G
from internal_dataset import views as V
from internal_dataset.sources import Crop, unpad


def crop(i, video="v", track="t", box=None, **kw):
    return Crop(uid=f"{video}/{track}/{i}", path=Path("x"), video=video, track=track, frame=i, box=box, **kw)


class AngleTests(unittest.TestCase):
    def test_sectors(self):
        for az, name in ((0, "front"), (90, "left"), (-90, "right"), (180, "rear"), (-180, "rear"), (50, "front_left"), (-130, "rear_right")):
            self.assertEqual(V.sector(az), name)

    def test_line_of_sight_and_not_the_camera_axis(self):
        """A car that drives straight past the camera turns its side to it, although its direction relative to the camera axis is constant."""
        cam, crops = np.array([0.0, 0.0, 6.0]), []
        for i in range(40):
            p = np.array([-4.0, 40.0 - i, 0.0])
            crops.append(crop(i, time_s=i / 10, pos=(p[0], p[1]), dist=float(np.linalg.norm(cam - p))))
        for i in range(40):  # another lane, so that the camera position is determined
            p = np.array([4.0, 2.0 + i, 0.0])
            crops.append(crop(i, track="u", time_s=i / 10, pos=(p[0], p[1]), dist=float(np.linalg.norm(cam - p))))
        V.set_azimuths(crops)
        self.assertAlmostEqual(crops[0].azimuth, np.degrees(np.arctan2(4, 40)), delta=0.5)
        self.assertGreater(crops[37].azimuth, 50)

    def test_no_camera_no_angle(self):
        crops = [crop(i, time_s=i / 10, pos=(1.0, float(i)), dist=5.0) for i in range(2)]
        V.set_azimuths(crops)
        self.assertTrue(all(c.azimuth is None for c in crops))


class GroupTests(unittest.TestCase):
    def test_split_points_cut_a_swapped_track(self):
        a, b = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
        rng = np.random.default_rng(0)
        x = np.array([a] * 8 + [b] * 7) + rng.normal(0, 0.03, (15, 3))
        self.assertEqual(G.split_points(x, 0.8), [0, 8])
        self.assertEqual(G.split_points(x[:8], 0.8), [0])

    def test_safe_parts_cut_where_boxes_touch_and_at_gaps(self):
        far, one, two = (500, 0, 10, 10), [], []
        for i in range(30):
            one.append(crop(i, track="1", box=(100, 0, 50, 50)))
            two.append(crop(i, track="2", box=(120, 0, 50, 50) if 10 <= i < 13 else far))
        late = [crop(i, track="3", box=(900, 0, 9, 9)) for i in [*range(5), *range(20, 25)]]
        other_video = [crop(i, video="w", track="9", box=(100, 0, 50, 50)) for i in range(30)]
        parts = {}
        for p in G.safe_parts(one + two + late + other_video):
            parts.setdefault((p[0].video, p[0].track), []).append([c.frame for c in p])
        self.assertEqual(parts[("v", "1")], [list(range(10)), list(range(13, 30))])
        self.assertEqual(parts[("v", "2")], [list(range(10)), list(range(13, 30))])
        self.assertEqual(parts[("v", "3")], [list(range(5)), list(range(20, 25))])
        self.assertEqual(parts[("w", "9")], [list(range(30))])

    def test_cluster_respects_cannot_link_and_allowed(self):
        x = np.array([[1, 0], [1, 0.01], [1, 0.02], [0, 1]], float)
        lab = G.cluster(x, 0.9)
        self.assertEqual(len(set(lab[:3])), 1)
        self.assertNotEqual(lab[0], lab[3])
        lab = G.cluster(x, 0.9, {0: {1}, 1: {0}})
        self.assertNotEqual(lab[0], lab[1])
        lab = G.cluster(x, 0.9, None, lambda i, j: False)
        self.assertEqual(len(set(lab)), 4)

    def test_neighbours_are_searched_inside_a_video(self):
        """200 near-copies in another video must not push the true partner out of the k nearest neighbours."""
        rng = np.random.default_rng(0)
        x = np.r_[[[1, 0, 0]], [[1, 0.2, 0]], np.array([1, 0, 0]) + rng.normal(0, 0.01, (200, 3))]
        video = ["a", "a"] + ["b"] * 200
        has = lambda e: (0, 1) in set(zip(e[0].tolist(), e[1].tolist()))  # noqa: E731
        self.assertFalse(has(G.edges(x, 10)))
        e = G.edges(x, 10, within=video)
        self.assertTrue(has(e))
        self.assertTrue(all(video[i] == video[j] for i, j in zip(e[0], e[1])))
        self.assertTrue((np.diff(e[2]) <= 0).all())

    def test_same_frame(self):
        a, b, c = [crop(1), crop(2)], [crop(2, track="u")], [crop(2, video="w")]
        got = G.same_frame([a, b, c])
        self.assertIn(1, got[0])
        self.assertFalse(got.get(2))

    def test_calibrate_refuses_an_encoder_that_cannot_label(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(300, 4))
        with self.assertRaisesRegex(SystemExit, "no similarity threshold"):
            G.calibrate(x, np.arange(300) // 3, None, 0.95)
        with self.assertRaisesRegex(SystemExit, "more annotated videos"):
            G.calibrate(np.eye(8), [0, 0, 1, 1, 2, 2, 3, 3], None, 0.95)

    def test_calibrate_finds_a_clean_threshold(self):
        rng = np.random.default_rng(0)
        truth = np.arange(200) // 2
        x = rng.normal(size=(100, 32))[truth] + rng.normal(0, 0.2, (200, 32))
        t, _ = G.calibrate(x, truth, None, 0.95)
        s = G.pair_scores(G.cluster(x, t), truth)
        self.assertGreater(s["precision"], 0.95)
        self.assertGreater(s["recall"], 0.95)


class ColourTests(unittest.TestCase):
    def test_plain_colours(self):
        for name, bgr in {"white": (235, 235, 235), "black": (20, 20, 20), "silver_gray": (130, 130, 130), "red": (30, 30, 190), "blue": (170, 70, 30),
                          "green": (60, 130, 40), "yellow": (40, 200, 230)}.items():
            for road in (70, 128, 185):
                im = np.full((60, 90, 3), road, np.uint8)
                im[5:50, 5:85] = bgr
                self.assertEqual(A.COLOURS[A.pixel_colour(im).argmax()], name, f"road {road}")

    def test_neighbours_are_compatible_and_opposites_are_not(self):
        p = lambda c: np.eye(len(A.COLOURS))[A.COLOURS.index(c)] * 0.9 + 0.1 / len(A.COLOURS)  # noqa: E731
        self.assertGreater(A.compatible(p("white"), p("silver_gray"))[0, 0], A.compatible(p("white"), p("black"))[0, 0])
        self.assertLess(A.compatible(p("red"), p("blue"))[0, 0], 0.5)
        self.assertGreater(A.compatible(p("red"), p("red"))[0, 0], 0.5)

    def test_night_images_are_monochrome(self):
        rng = np.random.default_rng(0)
        grey = [np.repeat(rng.integers(0, 256, (40, 40, 1)), 3, 2).astype(np.uint8) for _ in range(12)]
        self.assertTrue(A.is_monochrome(grey))
        self.assertFalse(A.is_monochrome(grey[:5]))  # too few images to say so
        self.assertFalse(A.is_monochrome([rng.integers(0, 256, (40, 40, 3)).astype(np.uint8) for _ in range(12)]))

    def test_unpad(self):
        im = np.zeros((100, 100, 3), np.uint8)
        im[30:70] = 90
        self.assertEqual(unpad(im).shape[:2], (40, 100))
        self.assertEqual(unpad(im, (0, 30)).shape[:2], (40, 100))
        self.assertEqual(unpad(im[30:70]).shape[:2], (40, 100))


if __name__ == "__main__":
    unittest.main()
