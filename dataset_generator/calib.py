"""MESTA camera calibration: parameter parsing, pinhole camera and road-plane back-projection.

The `Parameters`, `Camera`, `Plane` and `zopen` classes are taken from the calibration code used
in production (parameter names are the MESTA ones, e.g. "cam[context]/focal"). Only the drawing
helpers and the imports of the internal modules were removed. `CameraView` and `load_calibration`
are thin wrappers that the pipeline uses.
"""
from __future__ import annotations

import gzip
import lzma
import math
import xml.etree.ElementTree as et
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np


class CalibrationError(Exception):
    pass


def zopen(filename, mode="r"):
    """ Utility function to open a file either compressed or not """
    if filename.endswith(".gz"):
        return gzip.open(filename, mode)
    if filename.endswith(".xz"):
        return lzma.open(filename, mode)
    else:
        return open(filename, mode)


class Parameters:
    """ MESTA equipment parameters parsing class """

    def __init__(self, xml):
        self.xml = xml

    def read(self, name):
        node = self.xml.find("./parameter[@name='{}']".format(name))
        if node is None:
            raise CalibrationError(f"missing calibration parameter {name!r}")
        return node.get("value")

    def has(self, name):
        return self.xml.find("./parameter[@name='{}']".format(name)) is not None

    def readfloat(self, name):
        return float(self.read(name))

    def readint(self, name):
        return int(self.read(name))


class Plane:
    """ 2D plane defined by 1 point & 1 normal vector """
    def __init__(self, point, normal):
        self.point = np.array(point)
        self.normal = np.array(normal)


class Camera:
    """ Pinhole camera class """

    class Line:
        """ 1D line defined by 1 point & 1 director vector """
        def __init__(self, point, director):
            self.point = point
            self.director = director

    class Rectangle:
        def __init__(self, width, height):
            self.width = width
            self.height = height

    class Intrinsics:
        """ Camera intrinsic parameters """
        def __init__(self, params):
            self.sensor = Camera.Rectangle(params.readfloat("cam[context]/cam_sensor_width")/1000,
                                           params.readfloat("cam[context]/cam_sensor_height")/1000)  # mm -> m
            self.image = Camera.Rectangle(params.readint("cam[context]/image_width"),
                                          params.readint("cam[context]/image_height"))
            self.pixel = Camera.Rectangle(self.sensor.width / self.image.width,
                                          self.sensor.height / self.image.height)

            self.focal = params.readfloat("cam[context]/focal")/1000  # mm -> m

            # Translation vector from image coordinates system (in focal plane) to camera coordinates system
            self.image2cam = np.float32([self.sensor.width/2, self.sensor.height/2, -self.focal])

    class Extrinsics:
        """ Camera extrinsic parameters """
        def __init__(self, params):
            x = params.readfloat("cam[context]/dist_l1")
            y = params.readfloat("cam[context]/road_dist")
            z = params.readfloat("cam[context]/z")
            alpha = params.readfloat("cam[context]/azimuth")
            beta = params.readfloat("cam[context]/elevation")
            gamma = params.readfloat("cam[context]/roll")

            # Apply sign convention according to equipment installation configuration
            x = -x  # always by convention
            side = params.read("cam[context]/road_side")
            direction = params.read("cam[context]/camera_dir")
            if   (side == "verge"   and direction == "approach"): alpha = -alpha
            elif (side == "verge"   and direction == "receding"): y = -y
            elif (side == "central" and direction == "approach"): y = -y
            elif (side == "central" and direction == "receding"): alpha = -alpha

            # Translation vector from road coordinates system to camera coordinates system
            self.translation = np.float32([x, y, z])

            # Compute camera rotation matrix given 3 euler angles (rotation is ZXZ)
            # 1st rotation around z axis (aka 'precession')
            theta = math.pi/2 + math.radians(alpha)
            rotz1 = np.float32([[ math.cos(theta), math.sin(theta), 0],
                                [-math.sin(theta), math.cos(theta), 0],
                                [               0,               0, 1]])
            # rotation around x axis (aka 'nutation')
            theta = math.pi/2 + math.radians(beta)
            rotx = np.float32([[1,                0,               0],
                               [0,  math.cos(theta), math.sin(theta)],
                               [0, -math.sin(theta), math.cos(theta)]])
            # 2nd rotation around z axis (aka 'intrinsic')
            theta = math.pi + math.radians(gamma)
            rotz2 = np.float32([[ math.cos(theta), math.sin(theta), 0],
                                [-math.sin(theta), math.cos(theta), 0],
                                [               0,               0, 1]])

            self.rotation = np.dot(np.dot(rotz2, rotx), rotz1)

    def __init__(self, params, subwindow=False, roi=None):
        self.intrinsics = self.Intrinsics(params)
        self.extrinsics = self.Extrinsics(params)

        self.factor = 1.0
        self.offsetx = 0
        self.offsety = 0

        if subwindow:
            # Video sub window (the video frames are the resized/cropped live window)
            window = self.Rectangle(params.readint("sw/camera/live/resizing/width"),
                                    params.readint("sw/camera/live/resizing/height"))

            # Compute resize factor & crop offsets to fit video window (crop is centered)
            hscale = float(window.width / self.intrinsics.image.width)
            vscale = float(window.height / self.intrinsics.image.height)
            self.factor = max(hscale, vscale)

            if hscale < vscale:
                self.offsetx = int((self.intrinsics.image.width - window.width / self.factor) / 2)
            elif hscale > vscale:
                self.offsety = int((self.intrinsics.image.height - window.height / self.factor) / 2)

        if roi:
            self.offsetx += roi[0]
            self.offsety += roi[1]

    def _translate(self, point):
        """ Translation from road coordinates system to camera coordinates system """
        return point - self.extrinsics.translation

    def _translateinv(self, point):
        """ Translation from camera coordinates system to road coordinates system """
        return point + self.extrinsics.translation

    def _rotate(self, point):
        """ Rotation from road coordinates system to camera coordinates system """
        return np.dot(self.extrinsics.rotation, point)

    def _rotateinv(self, point):
        """ Rotation from camera coordinates system to road coordinates system """
        return np.dot(np.transpose(self.extrinsics.rotation), point)

    def _intersection(self, line, plane, epsilon=1e-9):
        """ Line/Plane intersection point as per https://gist.github.com/TimSC/8c25ca941d614bf48ebba6b473747d72 """
        s = plane.normal.dot(line.director)
        if abs(s) < epsilon:
            raise RuntimeError("no intersection or line is within plane")
        w = line.point - plane.point
        si = -plane.normal.dot(w) / s
        psi = w + si * line.director + plane.point
        return psi

    def project(self, point):
        """ Project a 3D point from road to camera image (return corresponding pixel, integer) """
        u, v = self.project_float(point)
        return (int(u), int(v))

    def project_float(self, point):
        """ Same as project() without the integer truncation (used for tests and sub-pixel work) """
        point_cam = self._rotate(self._translate(np.asarray(point, dtype=float)))
        point_focal_plane = np.float32([self.intrinsics.focal * point_cam[0] / point_cam[2],
                                        self.intrinsics.focal * point_cam[1] / point_cam[2],
                                        self.intrinsics.focal])
        point_image = self.intrinsics.image2cam + point_focal_plane
        u = point_image[0] / self.intrinsics.pixel.width
        v = point_image[1] / self.intrinsics.pixel.height
        u = self.factor * (u - self.offsetx)
        v = self.factor * (v - self.offsety)
        return float(u), float(v)

    def projectinv(self, u, v, plane):
        """
        Back project a pixel from image to road coordinates system (assuming one coordinate)
        u (float):     pixel x-coordinate in image
        v (float):     pixel y-coordinate in image
        plane (Plane): plane the back projected pixel belongs to
        """
        # Compute pixel coordinates in original camera image (before window resize/crop)
        u = u / self.factor + self.offsetx
        v = v / self.factor + self.offsety

        # Image (2D) to camera (3D) coordinates system
        point_cam = np.array([(u - self.intrinsics.image.width/2) * self.intrinsics.pixel.width,
                              (v - self.intrinsics.image.height/2) * self.intrinsics.pixel.height,
                              self.intrinsics.focal])

        # Camera (3D) coordinates system to road (3D) coordinates system
        point_road = self._translateinv(self._rotateinv(point_cam))

        # Project point to plane
        camera_position = self.extrinsics.translation
        line = self.Line(camera_position, point_road - camera_position)
        return self._intersection(line, plane)


@dataclass
class CameraView:
    """What the pipeline needs from a calibrated camera; wraps `Camera`."""
    camera: Camera

    @property
    def image_width(self) -> int:
        return self.camera.intrinsics.image.width

    @property
    def image_height(self) -> int:
        return self.camera.intrinsics.image.height

    @property
    def extrinsics(self):
        return self.camera.extrinsics

    @property
    def cx(self) -> float:
        return self.image_width / 2

    @property
    def cy(self) -> float:
        return self.image_height / 2

    def project(self, point):
        return self.camera.project_float(point)

    def project_float(self, point):
        return self.camera.project_float(point)

    def projectinv(self, u: float, v: float, plane: Plane) -> Optional[np.ndarray]:
        """Road point under pixel (u, v), or None if the ray misses the plane or the point is behind the camera."""
        try:
            X = self.camera.projectinv(u, v, plane)
        except RuntimeError:
            return None
        # the hit must be in front of the camera (positive depth along the optical axis)
        depth = self.camera._rotate(self.camera._translate(np.asarray(X, dtype=float)))[2]
        if depth <= 0:
            return None
        return np.asarray(X, dtype=float)

    def distance_to_point(self, X) -> float:
        """Distance in metres between the camera centre and a road point (as in the production code)."""
        return float(np.linalg.norm(self.extrinsics.translation - np.asarray(X, dtype=float)))


@dataclass
class Calibration:
    camera: CameraView
    subwindow: bool
    road_side: Optional[str]
    camera_dir: Optional[str]
    lane_count: Optional[int]
    lane_widths: list = field(default_factory=list)


def calibration_from_root(root, video_size: Optional[tuple] = None) -> Calibration:
    """Build the camera from parsed MESTA XML.

    The video frames are either the full calibrated image (subwindow=False) or the live window
    `sw/camera/live/resizing` (subwindow=True). With `video_size` given, the mode is chosen by the
    frame size; without it the full image is used. A size that matches neither is an error.
    """
    P = Parameters(root)
    full = Camera(P, subwindow=False)
    subwindow = False
    if video_size is not None and tuple(video_size) != (full.intrinsics.image.width, full.intrinsics.image.height):
        if P.has("sw/camera/live/resizing/width") and \
           tuple(video_size) == (P.readint("sw/camera/live/resizing/width"),
                                 P.readint("sw/camera/live/resizing/height")):
            subwindow = True
            full = Camera(P, subwindow=True)
        else:
            raise CalibrationError(
                f"calibration_mismatch: video {video_size} matches neither the calibrated image "
                f"{full.intrinsics.image.width}x{full.intrinsics.image.height} nor the live window")

    lane_count = P.readint("lane/lane_count") if P.has("lane/lane_count") else None
    lane_widths = []
    for a in ("a", "b", "c", "d", "e", "f", "g", "h")[:lane_count or 0]:
        if P.has(f"lane[{a}]/width"):
            lane_widths.append(P.readfloat(f"lane[{a}]/width"))
    return Calibration(
        camera=CameraView(full),
        subwindow=subwindow,
        road_side=P.read("cam[context]/road_side"),
        camera_dir=P.read("cam[context]/camera_dir"),
        lane_count=lane_count,
        lane_widths=lane_widths,
    )


def load_calibration(path: Path, video_size: Optional[tuple] = None) -> Calibration:
    try:
        with zopen(str(path)) as fh:
            root = et.fromstring(fh.read())
    except (et.ParseError, OSError) as e:
        raise CalibrationError(f"{path}: cannot read calibration: {e}") from e
    return calibration_from_root(root, video_size)
