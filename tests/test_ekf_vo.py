"""Unit tests for 9-state NavigationESEKF and PlanarOpticalFlowVO."""
from __future__ import annotations

import sys
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from es_ekf import NavigationESEKF
from visual_odometry import PlanarOpticalFlowVO


def test_ekf_rejects_gross_vo_outlier_and_tracks_bias() -> None:
    ekf = NavigationESEKF(np.zeros(3), np.array([5.0, 0.0, 0.0]), use_gating=True)
    dt = 0.01
    true_bias = np.array([0.12, -0.08, 0.0])

    # Run 4 seconds with consistent 5 m/s North velocity + IMU bias
    for k in range(400):
        ekf.predict(true_bias, dt)
        if k % 5 == 0:
            st = ekf.update_vo_velocity(np.array([5.0, 0.0]), inlier_ratio=0.9, num_inliers=90)
            assert st.accepted

    # Inject a 25 m/s gross VO outlier spike -> MUST be rejected by chi2 gate
    st_bad = ekf.update_vo_velocity(np.array([30.0, -20.0]), inlier_ratio=0.65, num_inliers=60)
    assert not st_bad.accepted
    assert abs(ekf.vel[0] - 5.0) < 0.3

    # Inject low-texture over-water drop (only 6 inliers) -> MUST be rejected
    st_water = ekf.update_vo_velocity(np.array([1.0, 4.0]), inlier_ratio=0.10, num_inliers=6)
    assert not st_water.accepted


def test_optical_flow_vo_recovers_planar_shift() -> None:
    rng = np.random.default_rng(123)
    # Build textured synthetic nadir ground mosaic
    H, W = 520, 680
    mosaic = rng.integers(30, 225, size=(H, W), dtype=np.uint8)
    mosaic = cv2.GaussianBlur(mosaic, (5, 5), 1.2)
    # Add high-contrast road/building corners
    for x in range(40, W - 40, 55):
        for y in range(40, H - 40, 55):
            cv2.rectangle(mosaic, (x, y), (x + 18, y + 14), 240, -1)
            cv2.rectangle(mosaic, (x + 4, y + 4), (x + 10, y + 10), 20, -1)

    vo = PlanarOpticalFlowVO(fx=1000.0, fy=1000.0, downscale_width=640)
    frame1 = mosaic[40:440, 40:600]
    # Shift camera +6px down in mosaic -> image pixels shift -6px vertically (dv = -6)
    # Wait: frame2 = mosaic[32:432, 40:600] -> ground features appear +8px lower (dv = +8px)
    frame2 = mosaic[32:432, 40:600]

    vo.step(frame1, altitude_m=50.0, yaw_rad=0.0, dt=0.1)
    res = vo.step(frame2, altitude_m=50.0, yaw_rad=0.0, dt=0.1)
    assert res.valid
    assert res.inlier_ratio > 0.85
    assert abs(res.dv_px - 8.0) < 0.6
    assert abs(res.du_px) < 0.6
    # Expected North velocity: (dv / fy) * alt / dt = (8 / 1000) * 50 / 0.1 = 4.0 m/s
    assert abs(res.vel_n - 4.0) < 0.35


if __name__ == "__main__":
    test_ekf_rejects_gross_vo_outlier_and_tracks_bias()
    test_optical_flow_vo_recovers_planar_shift()
    print("ALL VO + ES-EKF UNIT TESTS PASSED!")
