# UAV GPS-Denied Navigation: Optical-Flow VO, 9-State ES-EKF & ArduPilot EKF3 V&V

> **Engineering question:** When GPS is jammed for 50 seconds mid-flight (`SIM_GPS1_ENABLE=0`), how accurately can monocular nadir Optical-Flow Visual Odometry fused with MEMS IMU + Barometer in a 9-state Error-State EKF hold 3D position, what breaks it (gross VO outliers, low-texture over-water terrain, MAVLink packet loss/delay, frame vibration), and how do Cholesky Mahalanobis innovation gating + automated ArduPilot DataFlash `.BIN` log diagnostics catch those faults before crash?

Part of a 3-repository airborne UAV autonomy stack:
1. **Perception & Edge Deployment:** [`uav-small-object-pipeline`](https://github.com/nazarii-nalyvaiko-bs/uav-small-object-pipeline) (VisDrone-DET, CWD Distillation, INT8 PTQ, C++17 ONNX Runtime)
2. **Terminal Target Tracking:** [`uav-last-mile-tracking`](https://github.com/nazarii-nalyvaiko-bs/uav-last-mile-tracking) (Kalman + Two-Stage ByteTrack + Fourier MOSSE FFT + PSR gating)
3. **GPS-Denied Navigation & EKF3 V&V:** `uav-gps-denied-vo-ekf` *(this repository)*

---

## 1. Closed-Loop 6-Scenario Fault-Injection V&V Results

Evaluated over a 90-second 3D UAV patrol trajectory (`100 Hz` MEMS IMU with drift + random-walk accelerometer bias, `20 Hz` barometer, `20 Hz` optical-flow VO, `5 Hz` GPS jammed during `t = 20..70 s`). All three estimators receive identical noisy sensor streams and fault injections per scenario.

| Scenario | Fault Condition | Safety Gate | IMU Only Max Drift | VO+EKF Ungated Max | **VO+ES-EKF Gated Max** | **Gated RMSE** | Outlier Rejection | V&V Gate |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| **`S1_nominal_gps`** | Healthy GPS + VO baseline | `3.0 m` | `0.67 m` | `0.66 m` | **`0.66 m`** | `0.17 m` | - | **PASS** |
| **`S2_gps_jamming_50s`** | 50s full GPS blackout (`t=20..70s`) | `6.0 m` | `28.77 m` | `0.92 m` | **`0.94 m`** | `0.67 m` | - | **PASS** |
| **`S3_gps_jam_vo_outliers`** | 50s GPS jam + 8% gross VO spikes (`18-30 m/s`) | `8.0 m` | `47.64 m` | `5.77 m` | **`0.51 m`** | `0.32 m` | **`100%`** | **PASS** |
| **`S4_low_texture_over_water`** | 50s GPS jam + 10s over-water low-texture drop | `12.0 m` | `18.97 m` | `5.71 m` | **`1.77 m`** | `0.73 m` | **`100%`** | **PASS** |
| **`S5_mavlink_drop_latency`** | 50s GPS jam + 25% MAVLink loss + `120 ms` delay | `10.0 m` | `42.26 m` | `4.36 m` | **`1.71 m`** | `1.08 m` | **`100%`** | **PASS** |
| **`S6_high_vibration_imu`** | 50s GPS jam + `4x` IMU vibration & bias jump | `12.0 m` | `41.23 m` | `8.66 m` | **`0.85 m`** | `0.62 m` | **`100%`** | **PASS** |

![GPS-Denied Trajectories](assets/01_gps_denied_trajectories.png)

![Fault Injection Scorecard](assets/02_fault_injection_scorecard.png)

---

## 2. Real Aerial Optical-Flow VO Benchmark (`VisDrone2019-MOT`)

`src/visual_odometry.py` implements forward-backward Pyramidal Lucas-Kanade optical flow (`cv2.goodFeaturesToTrack` + `cv2.calcOpticalFlowPyrLK`) with RANSAC planar similarity estimation (`cv2.estimateAffinePartial2D`) to reject moving ground vehicles and output metric NED velocity plus real-time visual quality telemetry.

Benchmarked on real continuous aerial UAV footage (`uav0000305_00000_v`, `120` frames, Apple Silicon CPU, downscaled to `640px` width):

| Regime | Valid Lock Rate | Mean RANSAC Inliers | Mean Inlier Ratio | Mean CPU Latency | p95 CPU Latency | CPU FPS |
|---|---:|---:|---:|---:|---:|---:|
| **`clean`** | `100.0%` | `246.4` | `95.0%` | **`8.70 ms`** | `12.59 ms` | **`114.9 FPS`** |
| **`gimbal_blur_k13`** (periodic 13px directional blur) | `100.0%` | `246.0` | `95.0%` | **`6.74 ms`** | `11.24 ms` | **`148.4 FPS`** |

---

## 3. Real ArduPilot SITL DataFlash `.BIN` Diagnostics (`src/ardupilot_bin_analyzer.py`)

Directly parses ArduCopter `.BIN` flight logs via `pymavlink` (`MODE`, `ERR`, `CTUN`, `VIBE`, `XKF4`, `GPS`) and classifies EKF3 health, vibration clipping, and GPS failsafe transitions automatically. Verified against real local ArduCopter SITL flights (including an intentional mid-flight `SIM_GPS1_ENABLE=0` + vibration injection test):

| Flight Log | Duration | Max Alt | Peak Vibe (`m/s^2`) | Peak `XKF4` (`SP / SV`) | Automated Root-Cause Diagnosis | Verdict |
|---|---:|---:|---:|---:|---|:---:|
| `00000001.BIN` | `76.6 s` | `20.1 m` | `1.4` | `0.03 / 0.05` | `NOMINAL_FLIGHT` | **PASS** |
| `00000002.BIN` | `1275.1 s` | `34.3 m` | `26.4` | `0.12 / 0.30` | `GPS_LOSS_DETECTED (drops=1, min_sats=3); EKF_FAILSAFE_TRIGGERED` | **FAIL** |
| `00000003.BIN` | `1311.6 s` | `42.9 m` | `1.7` | `0.03 / 0.06` | `NOMINAL_FLIGHT` | **PASS** |

`src/mavlink_vision_bridge.py` provides the companion-computer MAVLink bridge (`VISION_SPEED_ESTIMATE` + `VISION_POSITION_ESTIMATE` with inlier-scaled covariance) and ArduPilot EKF3 Source Set 2 configuration (`VISO_TYPE=1`, `EK3_SRC2_POSXY=6`, `EK3_SRC2_VELXY=6`, `VISO_DELAY_MS=40`).

---

## 4. Mathematical Formulation (`src/es_ekf.py`)

- **State vector (Local NED):**

```math
\mathbf{x} = [p_N, p_E, p_D, v_N, v_E, v_D, b_{aN}, b_{aE}, b_{aD}]^T \in \mathbb{R}^9
```

  Explicitly estimating accelerometer bias $\mathbf{b}_a$ is essential: without bias observability, a modest $0.07\ \text{m/s}^2$ MEMS bias produces $\frac{1}{2} b_a t^2 \approx 87\ \text{m}$ drift over 50 s of GPS denial.
- **Joseph-stabilized Cholesky update:** Innovation covariance $S = H P H^T + R$ is factored via Cholesky ($S = L L^T$, avoiding explicit matrix inversion) to compute both Kalman gain $K$ and Normalized Innovation Squared (NIS):

```math
d_M^2 = \mathbf{y}^T S^{-1} \mathbf{y} = \lVert L^{-1}\mathbf{y} \rVert_2^2
```

- **Two-layer visual fault rejection:**
  1. **Pre-filter texture gate:** Rejects frames with `< 15` RANSAC inliers or `< 25%` inlier ratio (prevents poisoning velocity states over water/fog).
  2. **Chi-square Mahalanobis gate:** Rejects deceptive high-inlier outliers (e.g., moving convoy filling the camera FOV or gimbal glitch) whenever $d_M^2 > \chi^2_{2, 0.99} = 9.210$.
  3. **Adaptive covariance scaling:**

```math
\sigma_{\mathrm{VO}} = \sigma_0 \cdot \frac{1}{\max(r_{\mathrm{inlier}}, 0.25)} \cdot (1 + 3 \cdot \Delta t_{\mathrm{delay}})
```

---

## 5. Honest Limitations & Next Engineering Steps

1. **No attitude error states yet:** The current 9-state filter assumes roll/pitch/yaw come from the FCU AHRS (standard companion-computer velocity aiding). Full tightly coupled VIO requires a 15-state quaternion ES-EKF (`delta_theta` + gyro biases) so camera pitch/roll rates are directly decoupled from translational optical flow.
2. **Scale observability depends on AGL altitude:** Monocular nadir optical flow converts pixel velocity to metric velocity using barometer/rangefinder altitude $h$. Over sloped terrain, a downward LiDAR/radar rangefinder (`RNGFND1`) is strictly better than barometric height alone.
3. **Zero-loop-closure drift:** Pure velocity fusion has bounded drift rate rather than zero drift; long-endurance GPS-denied missions (`>10 min`) require periodic satellite-tile visual localization (DSM/ortho matching) to reset accumulated position random walk.

---

## 6. Quickstart & Verification

```bash
pip install -r requirements.txt

# 1. Run unit tests (ES-EKF outlier gating + Optical-Flow planar shift recovery)
python tests/test_ekf_vo.py

# 2. Run 6-scenario fault-injection V&V suite + real aerial VO benchmark
python src/fault_injection_vv.py

# 3. Generate trajectory & scorecard plots
python src/visualize_vv.py

# 4. Run automated diagnostics on ArduPilot DataFlash .BIN logs
python src/ardupilot_bin_analyzer.py /path/to/logs/

# 5. Validate MAVLink ExternalNav bridge configuration (or connect to SITL)
python src/mavlink_vision_bridge.py --dry-run
```
