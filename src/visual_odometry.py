"""Monocular Nadir Optical-Flow + RANSAC Homography Visual Odometry.

Runs directly on real aerial UAV video (e.g. VisDrone2019-MOT) or calibrated
synthetic nadir terrain frames:
  1. Shi-Tomasi corner detection with uniform grid masking
  2. Pyramidal Lucas-Kanade optical flow (forward + backward consistency check)
  3. RANSAC planar homography / affine decomposition to reject moving ground
     vehicles and extract clean background ego-motion (du, dv, dyaw)
  4. Metric NED velocity conversion given altitude AGL & camera intrinsics (fx, fy)
  5. Real-time visual health metrics (inlier_ratio, num_inliers, cpu_ms) for
     downstream EKF adaptive covariance scaling
"""
from __future__ import annotations

from dataclasses import dataclass
import time
import cv2
import numpy as np


@dataclass
class VOResult:
    valid: bool
    du_px: float
    dv_px: float
    dyaw_rad: float
    vel_n: float
    vel_e: float
    num_tracked: int
    num_inliers: int
    inlier_ratio: float
    cpu_ms: float


class PlanarOpticalFlowVO:
    """Real-time CPU monocular optical-flow visual odometry for UAV navigation."""

    def __init__(
        self,
        max_corners: int = 260,
        quality_level: float = 0.015,
        min_distance: int = 18,
        fb_thresh_px: float = 1.2,
        ransac_reproj_px: float = 2.5,
        fx: float = 1100.0,
        fy: float = 1100.0,
        downscale_width: int = 640,
    ) -> None:
        self.max_corners = max_corners
        self.quality_level = quality_level
        self.min_distance = min_distance
        self.fb_thresh_px = fb_thresh_px
        self.ransac_reproj_px = ransac_reproj_px
        self.fx = fx
        self.fy = fy
        self.downscale_width = downscale_width

        self._prev_gray: np.ndarray | None = None
        self._scale = 1.0

    def reset(self) -> None:
        self._prev_gray = None

    def _prep_gray(self, frame: np.ndarray) -> tuple[np.ndarray, float]:
        if frame.ndim == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame
        H, W = gray.shape[:2]
        if W > self.downscale_width:
            scale = self.downscale_width / float(W)
            gray = cv2.resize(
                gray,
                (self.downscale_width, int(round(H * scale))),
                interpolation=cv2.INTER_AREA,
            )
            return gray, scale
        return gray, 1.0

    def step(
        self,
        frame: np.ndarray,
        altitude_m: float = 50.0,
        yaw_rad: float = 0.0,
        dt: float = 1.0 / 30.0,
    ) -> VOResult:
        t0 = time.perf_counter()
        gray, scale = self._prep_gray(frame)
        self._scale = scale

        if self._prev_gray is None:
            self._prev_gray = gray
            return VOResult(
                valid=False, du_px=0.0, dv_px=0.0, dyaw_rad=0.0,
                vel_n=0.0, vel_e=0.0, num_tracked=0, num_inliers=0,
                inlier_ratio=0.0, cpu_ms=(time.perf_counter() - t0) * 1000.0,
            )

        pts0 = cv2.goodFeaturesToTrack(
            self._prev_gray,
            maxCorners=self.max_corners,
            qualityLevel=self.quality_level,
            minDistance=self.min_distance,
            blockSize=7,
        )
        if pts0 is None or len(pts0) < 12:
            self._prev_gray = gray
            return VOResult(
                valid=False, du_px=0.0, dv_px=0.0, dyaw_rad=0.0,
                vel_n=0.0, vel_e=0.0, num_tracked=0, num_inliers=0,
                inlier_ratio=0.0, cpu_ms=(time.perf_counter() - t0) * 1000.0,
            )

        lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )
        pts1, st_fwd, _ = cv2.calcOpticalFlowPyrLK(self._prev_gray, gray, pts0, None, **lk_params)
        pts0_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(gray, self._prev_gray, pts1, None, **lk_params)

        fb_err = np.linalg.norm((pts0 - pts0_back).reshape(-1, 2), axis=1)
        good = (st_fwd.reshape(-1) == 1) & (st_bwd.reshape(-1) == 1) & (fb_err < self.fb_thresh_px)

        p0 = pts0.reshape(-1, 2)[good]
        p1 = pts1.reshape(-1, 2)[good]
        num_tracked = len(p0)

        if num_tracked < 10:
            self._prev_gray = gray
            return VOResult(
                valid=False, du_px=0.0, dv_px=0.0, dyaw_rad=0.0,
                vel_n=0.0, vel_e=0.0, num_tracked=num_tracked, num_inliers=0,
                inlier_ratio=0.0, cpu_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Estimate planar similarity/affine transform via RANSAC to reject moving vehicles
        M, inlier_mask = cv2.estimateAffinePartial2D(
            p0, p1, method=cv2.RANSAC,
            ransacReprojThreshold=self.ransac_reproj_px,
            maxIters=500, confidence=0.99,
        )
        self._prev_gray = gray

        if M is None or inlier_mask is None:
            return VOResult(
                valid=False, du_px=0.0, dv_px=0.0, dyaw_rad=0.0,
                vel_n=0.0, vel_e=0.0, num_tracked=num_tracked, num_inliers=0,
                inlier_ratio=0.0, cpu_ms=(time.perf_counter() - t0) * 1000.0,
            )

        inliers = inlier_mask.reshape(-1).astype(bool)
        num_inliers = int(np.sum(inliers))
        inlier_ratio = num_inliers / max(num_tracked, 1)

        # Compute camera-center optical flow displacement from affine matrix
        H_g, W_g = gray.shape[:2]
        c_pt = np.array([W_g * 0.5, H_g * 0.5, 1.0], dtype=np.float64)
        c_next = M @ c_pt
        du_px = float(c_next[0] - c_pt[0]) / scale
        dv_px = float(c_next[1] - c_pt[1]) / scale
        dyaw_rad = float(np.arctan2(M[1, 0], M[0, 0]))

        # Nadir pinhole projection: ground motion = -camera motion
        # Body forward (+x_body) aligns with -v in nadir camera, body right (+y_body) aligns with +u
        fx_s = self.fx
        fy_s = self.fy
        dx_body = (dv_px / fy_s) * altitude_m
        dy_body = -(du_px / fx_s) * altitude_m

        # Rotate body displacement into NED using heading yaw
        cy, sy = np.cos(yaw_rad), np.sin(yaw_rad)
        dn = cy * dx_body - sy * dy_body
        de = sy * dx_body + cy * dy_body

        vel_n = dn / max(dt, 1e-4)
        vel_e = de / max(dt, 1e-4)

        return VOResult(
            valid=(num_inliers >= 12 and inlier_ratio >= 0.25),
            du_px=du_px,
            dv_px=dv_px,
            dyaw_rad=dyaw_rad,
            vel_n=float(vel_n),
            vel_e=float(vel_e),
            num_tracked=num_tracked,
            num_inliers=num_inliers,
            inlier_ratio=float(inlier_ratio),
            cpu_ms=(time.perf_counter() - t0) * 1000.0,
        )
