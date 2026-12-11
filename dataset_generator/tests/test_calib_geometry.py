import unittest
from pathlib import Path

import numpy as np

from dataset_generator.calib import Plane, load_calibration
from dataset_generator.geometry import (is_cut_by_edge, passes_min_size, map_class, letterbox_matrix,
                                        letterbox_crop, ground_fraction, heading_angle_deg, viewpoint_bin,
                                        toward_camera_xy)
from . import helpers as H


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
