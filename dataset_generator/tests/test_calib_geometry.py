import unittest
from pathlib import Path

import numpy as np

from dataset_generator.calib import Plane, load_calibration
from dataset_generator.geometry import (is_cut_by_edge, passes_min_size, map_class, letterbox_matrix,
                                        letterbox_crop, ground_fraction, view_azimuth_deg, viewpoint_bin)
from dataset_generator.pipeline import _viewpoint
from . import helpers as H


class ViewAngleTests(unittest.TestCase):
    def test_sides(self):
        """Driving along +y (north): the camera ahead sees the front, the one in the west sees the left side."""
        for to_camera, want, name in (((0, 9), 0, "front"), ((-9, 0), 90, "side"), ((9, 0), -90, "side"), ((-9, 9), 45, "front"),
                                      ((-9, -9), 135, "rear"), ((9, -9.1), -135.3, "rear")):
            az = view_azimuth_deg((0, 5), to_camera)
            self.assertAlmostEqual(az, want, delta=0.1)
            self.assertEqual(viewpoint_bin(az, 45, 135), name)
        self.assertAlmostEqual(abs(view_azimuth_deg((0, 5), (0, -9))), 180)
        self.assertIsNone(view_azimuth_deg((0, 0), (0, 9)))
        self.assertIsNone(view_azimuth_deg((0, 5), (0, 0)))
        self.assertEqual(viewpoint_bin(None, 45, 135), "unknown")

    def test_angle_turns_while_a_car_drives_straight_past(self):
        cam = np.array([0.0, -15.0])
        az = [view_azimuth_deg((0, -5), cam - np.array([3.0, y])) for y in (60.0, 20.0, 0.0, -10.0, -15.0, -20.0)]
        self.assertTrue(np.all(np.diff(np.abs(az)) > 0))
        self.assertLess(abs(az[0]), 5)
        self.assertAlmostEqual(abs(az[4]), 90)
        self.assertGreater(abs(az[5]), 90)

    def test_box_jitter_does_not_flip_the_direction(self):
        """25 fps, 10 m/s, half a pixel of jitter: between two frames the car moves less than the error of its position."""
        cam, plane, rng = H.camera(), Plane(point=[0, 0, 0], normal=[0, 0, 1]), np.random.default_rng(0)
        c = np.asarray(cam.extrinsics.translation, float)[:2]
        true = [np.array([3.0, 40.0 - 10.0 * i / 25]) for i in range(75)]
        pts = []
        for i, p in enumerate(true):
            u, v = cam.project(np.array([*p, 0.0]))
            pts.append((i, *(float(q) for q in cam.projectinv(u + rng.normal(0, 0.5), v + rng.normal(0, 0.5), plane)[:2])))
        view = {"speed_min_mps": 1.0, "front_max_deg": 45, "rear_min_deg": 135}
        error = lambda i, own, **kw: abs(_viewpoint(pts, i, own, 25.0, {**view, **kw}, c)[0] - view_azimuth_deg((0, -1), c - true[i]))  # noqa: E731
        self.assertLess(max(error(i, pts[i]) for i in range(75)), 5)
        self.assertLess(max(error(i, None) for i in range(75)), 5)  # the box of this frame is cut: position from the fitted line
        self.assertGreater(max(error(i, pts[i], window_s=0.04) for i in range(1, 74)), 90)  # what two frames alone would give

    def test_low_frame_rate_uses_the_neighbours(self):
        view = {"speed_min_mps": 1.0, "front_max_deg": 45, "rear_min_deg": 135}
        pts = [(0, 0.0, 30.0), (1, 0.0, 20.0), (2, 0.0, 10.0)]  # 1 frame per second: nobody else within +-0.5 s
        self.assertEqual(_viewpoint(pts, 1, pts[1], 1.0, view, (0.0, -15.0)), (0.0, "front", 10.0))
        self.assertEqual(_viewpoint(pts, 0, pts[0], 1.0, view, (0.0, -15.0))[1], "front")
        self.assertEqual(_viewpoint([pts[0], pts[2]], 1, None, 1.0, view, (0.0, -15.0))[1], "front")
        self.assertEqual(_viewpoint(pts, 5, None, 1.0, view, (0.0, -15.0)), (None, "unknown", None))
        self.assertEqual(_viewpoint(pts[:1], 0, pts[0], 1.0, view, (0.0, -15.0)), (None, "unknown", None))
        self.assertEqual(_viewpoint([], 0, None, 1.0, view, (0.0, -15.0)), (None, "unknown", None))

    def test_sign_agrees_with_the_image(self):
        """A car that comes towards us in the left half of the image shows us its left side, in the right half its right side. The image
        side comes from the calibrated projection, not from the road axes: this fails if the axes were mirrored."""
        cam = H.camera()
        c = np.asarray(cam.extrinsics.translation, float)
        for x in (-5.0, 5.0):
            p = np.array([c[0] + x, c[1] + 25.0, 0.0])
            left_in_image = cam.project(p)[0] < cam.project(np.array([c[0], c[1] + 25.0, 0.0]))[0]
            self.assertEqual(view_azimuth_deg((0, -5), c[:2] - p[:2]) > 0, left_in_image)
        self.assertAlmostEqual(float(np.linalg.det(cam.extrinsics.rotation)), 1.0, places=4)


class PinholeTests(unittest.TestCase):
    def test_round_trip_road_points(self):
        cam = H.camera()
        plane = Plane(point=[0, 0, 0], normal=[0, 0, 1])
        rng = np.random.default_rng(1)
        n_ok = 0
        worst = 0.0
        for _ in range(200):
            P = np.array([rng.uniform(-8, 8), rng.uniform(-5, 40), 0.0])
            u, v = cam.project_float(P)
            if not (0 <= u < H.W and 0 <= v < H.H):
                continue
            Q = cam.projectinv(u, v, plane)
            self.assertIsNotNone(Q)
            worst = max(worst, float(np.linalg.norm(Q - P)))
            n_ok += 1
        self.assertGreater(n_ok, 50)
        self.assertLess(worst, 1e-3, f"round-trip error {worst} m")

    def test_known_distance(self):
        cam = H.camera()
        # camera at (0,-15,6); road point (0,0,0): distance sqrt(15^2 + 6^2)
        d = cam.distance_to_point([0, 0, 0])
        self.assertAlmostEqual(d, np.hypot(15, 6), places=9)

    def test_horizon_has_no_road_hit(self):
        cam = H.camera()
        plane = Plane(point=[0, 0, 0], normal=[0, 0, 1])
        self.assertIsNone(cam.projectinv(cam.cx, 0.0, plane))  # above the horizon

    def test_calibration_file_round_trip(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "c.xml"
            H.write_calibration(p, road_side="verge")
            cal = load_calibration(p, video_size=(H.W, H.H))
            self.assertEqual((cal.camera.image_width, cal.camera.image_height), (H.W, H.H))
            self.assertEqual(cal.road_side, "verge")
            self.assertEqual(cal.lane_count, 2)
            self.assertEqual(cal.lane_widths, [3.5, 3.5])
            self.assertFalse(cal.subwindow)
            with self.assertRaises(Exception):
                load_calibration(p, video_size=(800, 600))
