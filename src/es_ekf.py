"""9-State Navigation Error-State Extended Kalman Filter (ES-EKF) for GPS-Denied UAV.

State vector in Local NED frame (meters, m/s, m/s^2):
    x = [pN, pE, pD, vN, vE, vD, baN, baE, baD]^T

Explicitly tracks 3D accelerometer bias (ba) because uncalibrated MEMS bias
(even 0.05-0.10 m/s^2) causes pure IMU dead-reckoning position error to grow
quadratically (0.5 * ba * t^2 -> 60-125 m drift in 50 s of GPS denial).

Fuses:
  - IMU specific force (100 Hz prediction with bias random walk)
  - GPS position & velocity (5 Hz when unjammed)
  - Barometer / rangefinder altitude (20 Hz, pD)
  - Monocular Visual Odometry NED velocity (20 Hz) with:
      * adaptive covariance R_vo scaled by optical-flow inlier quality
      * Cholesky Mahalanobis innovation gating (chi2_2, 99% = 9.210)
      * Normalized Innovation Squared (NIS) tracking for filter consistency V&V
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

CHI2_INV_99_DOF2 = 9.2103
CHI2_INV_99_DOF3 = 11.3449


@dataclass
class UpdateStats:
    accepted: bool
    nis: float
    innovation_norm: float


class NavigationESEKF:
    """9-state NED navigation filter with Mahalanobis innovation gating."""

    def __init__(
        self,
        init_pos: np.ndarray | None = None,
        init_vel: np.ndarray | None = None,
        accel_noise_std: float = 0.25,
        accel_bias_rw_std: float = 0.015,
        use_gating: bool = True,
        vo_gate_chi2: float = CHI2_INV_99_DOF2,
    ) -> None:
        self.x = np.zeros(9, dtype=np.float64)
        if init_pos is not None:
            self.x[0:3] = init_pos
        if init_vel is not None:
            self.x[3:6] = init_vel

        self.P = np.diag([
            1.0, 1.0, 1.0,        # pos variance (m^2)
            0.5, 0.5, 0.5,        # vel variance ((m/s)^2)
            0.04, 0.04, 0.04,     # accel bias variance ((m/s^2)^2)
        ]).astype(np.float64)

        self.accel_noise_std = accel_noise_std
        self.accel_bias_rw_std = accel_bias_rw_std
        self.use_gating = use_gating
        self.vo_gate_chi2 = vo_gate_chi2

        self.vo_accepted = 0
        self.vo_rejected = 0
        self.nis_history: list[float] = []

    def predict(self, accel_ned_meas: np.ndarray, dt: float, vibe_scale: float = 1.0) -> None:
        """Propagate 9-state kinematics using bias-corrected NED acceleration."""
        if dt <= 0.0:
            return
        a_corr = accel_ned_meas - self.x[6:9]

        # Kinematic integration
        self.x[0:3] = self.x[0:3] + self.x[3:6] * dt + 0.5 * a_corr * (dt ** 2)
        self.x[3:6] = self.x[3:6] + a_corr * dt

        # State transition Jacobian F (9x9)
        F = np.eye(9, dtype=np.float64)
        F[0:3, 3:6] = np.eye(3) * dt
        F[0:3, 6:9] = -0.5 * np.eye(3) * (dt ** 2)
        F[3:6, 6:9] = -np.eye(3) * dt

        # Continuous-to-discrete process noise Q
        sa2 = (self.accel_noise_std * vibe_scale) ** 2
        sb2 = (self.accel_bias_rw_std * max(1.0, 0.5 * vibe_scale)) ** 2
        Q = np.zeros((9, 9), dtype=np.float64)
        Q[0:3, 0:3] = np.eye(3) * (0.25 * sa2 * (dt ** 4) + 1e-6 * dt)
        Q[0:3, 3:6] = np.eye(3) * (0.5 * sa2 * (dt ** 3))
        Q[3:6, 0:3] = Q[0:3, 3:6]
        Q[3:6, 3:6] = np.eye(3) * (sa2 * (dt ** 2))
        Q[6:9, 6:9] = np.eye(3) * (sb2 * dt)

        self.P = F @ self.P @ F.T + Q
        self.P = 0.5 * (self.P + self.P.T)

    def _linear_update(
        self,
        z: np.ndarray,
        H: np.ndarray,
        R: np.ndarray,
        gate_chi2: float | None = None,
    ) -> UpdateStats:
        """Joseph-form measurement update with optional Cholesky Mahalanobis gate."""
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        m = len(z)
        L = np.linalg.cholesky(S + 1e-9 * np.eye(m))
        whitened = np.linalg.solve(L, y)
        nis = float(np.dot(whitened, whitened))
        innov_norm = float(np.linalg.norm(y))

        if self.use_gating and gate_chi2 is not None and nis > gate_chi2:
            return UpdateStats(accepted=False, nis=nis, innovation_norm=innov_norm)

        # Solve K = P H^T S^{-1} via Cholesky
        HP = H @ self.P
        K = np.linalg.solve(L.T, np.linalg.solve(L, HP)).T
        self.x = self.x + K @ y

        I_KH = np.eye(9) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        return UpdateStats(accepted=True, nis=nis, innovation_norm=innov_norm)

    def update_gps(
        self,
        pos_ned: np.ndarray,
        vel_ned: np.ndarray,
        pos_std: float = 0.8,
        vel_std: float = 0.2,
    ) -> UpdateStats:
        H = np.zeros((6, 9), dtype=np.float64)
        H[0:3, 0:3] = np.eye(3)
        H[3:6, 3:6] = np.eye(3)
        z = np.concatenate([pos_ned, vel_ned])
        R = np.diag([pos_std ** 2] * 3 + [vel_std ** 2] * 3)
        return self._linear_update(z, H, R, gate_chi2=None)

    def update_baro(self, down_pos: float, baro_std: float = 0.35) -> UpdateStats:
        H = np.zeros((1, 9), dtype=np.float64)
        H[0, 2] = 1.0
        z = np.array([down_pos], dtype=np.float64)
        R = np.array([[baro_std ** 2]], dtype=np.float64)
        return self._linear_update(z, H, R, gate_chi2=None)

    def update_vo_velocity(
        self,
        vel_ne: np.ndarray,
        base_vel_std: float = 0.28,
        inlier_ratio: float = 0.85,
        num_inliers: int = 80,
        latency_sec: float = 0.0,
    ) -> UpdateStats:
        """Fuse horizontal Visual Odometry velocity [vN, vE] with adaptive R & gating."""
        # Reject low-texture frames (e.g. over water / dense fog) before touching filter
        if self.use_gating and (num_inliers < 15 or inlier_ratio < 0.25):
            self.vo_rejected += 1
            return UpdateStats(accepted=False, nis=float("inf"), innovation_norm=float("nan"))

        # Scale measurement std inversely with visual feature quality & latency
        quality_scale = 1.0 / max(inlier_ratio, 0.25)
        latency_infl = 1.0 + 3.0 * max(0.0, latency_sec)
        sigma = base_vel_std * quality_scale * latency_infl

        H = np.zeros((2, 9), dtype=np.float64)
        H[0, 3] = 1.0
        H[1, 4] = 1.0
        R = np.diag([sigma ** 2, sigma ** 2])

        stats = self._linear_update(vel_ne, H, R, gate_chi2=self.vo_gate_chi2)
        if stats.accepted:
            self.vo_accepted += 1
            self.nis_history.append(stats.nis)
        else:
            self.vo_rejected += 1
        return stats

    @property
    def pos(self) -> np.ndarray:
        return self.x[0:3].copy()

    @property
    def vel(self) -> np.ndarray:
        return self.x[3:6].copy()

    @property
    def accel_bias(self) -> np.ndarray:
        return self.x[6:9].copy()
