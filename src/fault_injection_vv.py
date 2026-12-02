#!/usr/bin/env python3
"""Closed-loop 6-Scenario GPS-Denied V&V Suite + Real VisDrone Aerial VO Benchmark.

Part A (Closed-Loop Quantitative V&V):
  90-second 3D UAV patrol trajectory (takeoff -> 4-leg square patrol -> turns)
  at 100 Hz IMU, 20 Hz Baro, 20 Hz Visual Odometry, 5 Hz GPS (jammed t=20..70 s).
  Compares 3 estimators across 6 realistic defense fault scenarios:
    1. IMU_only        : Pure inertial dead reckoning during GPS denial
    2. VO_EKF_ungated  : ES-EKF fusing VO without Mahalanobis innovation gating
    3. VO_EKF_gated    : Full ES-EKF with adaptive R_vo + Mahalanobis chi2 gate

Part B (Real Aerial Video Optical-Flow VO Validation):
  Runs PlanarOpticalFlowVO on real continuous VisDrone2019-MOT UAV video
  under both clean and directional gimbal motion-blur conditions to verify
  real feature-tracking inlier ratios and sub-15 ms CPU latency.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from es_ekf import CHI2_INV_99_DOF2, NavigationESEKF
from visual_odometry import PlanarOpticalFlowVO


def generate_patrol_trajectory(duration_s: float = 90.0, hz: int = 100) -> dict[str, np.ndarray]:
    """Smooth analytical 3D patrol flight (closed figure-8 / patrol loop) with exact a(t), v(t), p(t)."""
    n = int(duration_s * hz)
    t = np.arange(n, dtype=np.float64) / hz

    # Smooth Lissajous patrol (120m x 90m footprint at ~6-9 m/s ground speed, gentle alt oscillation)
    wn = 2.0 * np.pi / 60.0
    we = 2.0 * np.pi / 45.0
    wd = 2.0 * np.pi / 50.0

    pN = 60.0 * np.sin(wn * t)
    pE = 45.0 * (1.0 - np.cos(we * t))
    pD = -40.0 - 4.0 * np.sin(wd * t)  # 36-44 m AGL (NED Down is negative)

    vN = 60.0 * wn * np.cos(wn * t)
    vE = 45.0 * we * np.sin(we * t)
    vD = -4.0 * wd * np.cos(wd * t)

    aN = -60.0 * (wn ** 2) * np.sin(wn * t)
    aE = 45.0 * (we ** 2) * np.cos(we * t)
    aD = 4.0 * (wd ** 2) * np.sin(wd * t)

    return {
        "t": t,
        "pos": np.stack([pN, pE, pD], axis=1),
        "vel": np.stack([vN, vE, vD], axis=1),
        "acc": np.stack([aN, aE, aD], axis=1),
    }


SCENARIO_SPECS = [
    {
        "id": "S1_nominal_gps",
        "title": "Nominal GPS + VO Baseline",
        "gps_jam": None,
        "vo_outlier_prob": 0.0,
        "vo_blackout": None,
        "mavlink_drop_prob": 0.0,
        "mavlink_delay_s": 0.0,
        "vibe_mult": 1.0,
        "pass_max_drift_m": 3.0,
    },
    {
        "id": "S2_gps_jamming_50s",
        "title": "50s Full GPS Jamming (t=20..70s)",
        "gps_jam": (20.0, 70.0),
        "vo_outlier_prob": 0.0,
        "vo_blackout": None,
        "mavlink_drop_prob": 0.0,
        "mavlink_delay_s": 0.0,
        "vibe_mult": 1.0,
        "pass_max_drift_m": 6.0,
    },
    {
        "id": "S3_gps_jam_vo_outliers",
        "title": "50s GPS Jam + 8% Gross VO Outlier Spikes (18-30 m/s)",
        "gps_jam": (20.0, 70.0),
        "vo_outlier_prob": 0.08,
        "vo_blackout": None,
        "mavlink_drop_prob": 0.0,
        "mavlink_delay_s": 0.0,
        "vibe_mult": 1.0,
        "pass_max_drift_m": 8.0,
    },
    {
        "id": "S4_low_texture_over_water",
        "title": "50s GPS Jam + 10s Over-Water Low-Texture VO Drop",
        "gps_jam": (20.0, 70.0),
        "vo_outlier_prob": 0.02,
        "vo_blackout": (40.0, 50.0),
        "mavlink_drop_prob": 0.0,
        "mavlink_delay_s": 0.0,
        "vibe_mult": 1.0,
        "pass_max_drift_m": 12.0,
    },
    {
        "id": "S5_mavlink_drop_latency",
        "title": "50s GPS Jam + 25% MAVLink Packet Loss + 120ms Jitter",
        "gps_jam": (20.0, 70.0),
        "vo_outlier_prob": 0.03,
        "vo_blackout": None,
        "mavlink_drop_prob": 0.25,
        "mavlink_delay_s": 0.12,
        "vibe_mult": 1.0,
        "pass_max_drift_m": 10.0,
    },
    {
        "id": "S6_high_vibration_imu",
        "title": "50s GPS Jam + 4x Frame Vibration & IMU Bias Jump",
        "gps_jam": (20.0, 70.0),
        "vo_outlier_prob": 0.04,
        "vo_blackout": None,
        "mavlink_drop_prob": 0.10,
        "mavlink_delay_s": 0.05,
        "vibe_mult": 4.0,
        "pass_max_drift_m": 12.0,
    },
]


def run_scenario(traj: dict[str, np.ndarray], spec: dict, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    t = traj["t"]
    pos_gt = traj["pos"]
    vel_gt = traj["vel"]
    acc_gt = traj["acc"]
    N = len(t)
    dt = float(t[1] - t[0])

    # Pre-generate realistic MEMS IMU bias + noise (identical across all 3 estimators!)
    true_bias = np.zeros((N, 3), dtype=np.float64)
    b = np.array([0.07, -0.06, 0.04], dtype=np.float64)
    vibe_mult = float(spec["vibe_mult"])
    for k in range(N):
        if vibe_mult > 1.0 and abs(t[k] - 30.0) < 0.005:
            b += np.array([0.14, -0.11, 0.08])  # mid-flight vibration-induced bias shift
        b += rng.normal(0.0, 0.004 * np.sqrt(dt), size=3)
        true_bias[k] = b

    imu_noise = rng.normal(0.0, 0.18 * vibe_mult, size=(N, 3))
    imu_meas = acc_gt + true_bias + imu_noise

    # Pre-generate VO measurements at 20 Hz (every 5th IMU step) with identical faults
    vo_events: dict[int, dict] = {}
    delay_steps = int(round(spec["mavlink_delay_s"] / dt))
    for k in range(0, N, 5):
        tk = float(t[k])
        if rng.random() < spec["mavlink_drop_prob"]:
            continue
        src_k = max(0, k - delay_steps)
        in_water = spec["vo_blackout"] is not None and (spec["vo_blackout"][0] <= tk <= spec["vo_blackout"][1])
        is_outlier = (not in_water) and (rng.random() < spec["vo_outlier_prob"])

        if in_water:
            # Low texture over water: huge random drift + low inlier count
            v_meas = vel_gt[src_k, :2] + rng.normal(0.0, 6.5, size=2)
            inlier_ratio = float(rng.uniform(0.08, 0.18))
            num_inliers = int(rng.integers(4, 12))
        elif is_outlier:
            # Moving convoy / glare / RANSAC failure spike
            mag = float(rng.uniform(18.0, 30.0))
            ang = float(rng.uniform(0.0, 2.0 * np.pi))
            v_meas = vel_gt[src_k, :2] + np.array([mag * np.cos(ang), mag * np.sin(ang)])
            inlier_ratio = float(rng.uniform(0.45, 0.72))  # deceptive moderate inliers!
            num_inliers = int(rng.integers(35, 70))
        else:
            v_meas = vel_gt[src_k, :2] + rng.normal(0.0, 0.24, size=2)
            inlier_ratio = float(rng.uniform(0.75, 0.94))
            num_inliers = int(rng.integers(65, 130))

        vo_events[k] = {
            "vel_ne": v_meas,
            "inlier_ratio": inlier_ratio,
            "num_inliers": num_inliers,
            "is_outlier": is_outlier,
            "in_water": in_water,
            "latency_s": float(spec["mavlink_delay_s"]),
        }

    # Pre-generate GPS (5 Hz = every 20th step) and Baro (20 Hz = every 5th step)
    gps_noise_p = rng.normal(0.0, 0.7, size=(N, 3))
    gps_noise_v = rng.normal(0.0, 0.15, size=(N, 3))
    baro_noise = rng.normal(0.0, 0.30, size=N)

    estimators = {
        "imu_only": NavigationESEKF(pos_gt[0], vel_gt[0], use_gating=True),
        "vo_ekf_ungated": NavigationESEKF(pos_gt[0], vel_gt[0], use_gating=False),
        "vo_ekf_gated": NavigationESEKF(pos_gt[0], vel_gt[0], use_gating=True, vo_gate_chi2=CHI2_INV_99_DOF2),
    }
    est_pos = {name: np.zeros((N, 3), dtype=np.float64) for name in estimators}
    outliers_total = 0
    outliers_rejected_gated = 0

    for k in range(N):
        tk = float(t[k])
        gps_jammed = spec["gps_jam"] is not None and (spec["gps_jam"][0] <= tk <= spec["gps_jam"][1])

        for name, ekf in estimators.items():
            if k > 0:
                ekf.predict(imu_meas[k], dt, vibe_scale=vibe_mult if name == "vo_ekf_gated" else 1.0)
            if k % 5 == 0:
                ekf.update_baro(float(pos_gt[k, 2] + baro_noise[k]))
            if (not gps_jammed) and (k % 20 == 0):
                ekf.update_gps(pos_gt[k] + gps_noise_p[k], vel_gt[k] + gps_noise_v[k])
            if name != "imu_only" and k in vo_events:
                ev = vo_events[k]
                st = ekf.update_vo_velocity(
                    ev["vel_ne"],
                    inlier_ratio=ev["inlier_ratio"],
                    num_inliers=ev["num_inliers"],
                    latency_sec=ev["latency_s"],
                )
                if name == "vo_ekf_gated" and ev["is_outlier"]:
                    outliers_total += 1
                    if not st.accepted:
                        outliers_rejected_gated += 1
            est_pos[name][k] = ekf.pos

    # Evaluate horizontal error during GPS-denied window (or whole flight for S1)
    if spec["gps_jam"] is not None:
        mask = (t >= spec["gps_jam"][0]) & (t <= spec["gps_jam"][1])
    else:
        mask = np.ones(N, dtype=bool)

    out_est = {}
    for name, ep in est_pos.items():
        err_ne = np.linalg.norm(ep[mask, :2] - pos_gt[mask, :2], axis=1)
        ekf = estimators[name]
        nis_arr = np.array(ekf.nis_history, dtype=np.float64) if ekf.nis_history else np.array([0.0])
        max_drift = float(np.max(err_ne))
        out_est[name] = {
            "rmse_ne_m": round(float(np.sqrt(np.mean(err_ne ** 2))), 3),
            "p95_ne_m": round(float(np.percentile(err_ne, 95)), 3),
            "max_drift_ne_m": round(max_drift, 3),
            "final_drift_ne_m": round(float(err_ne[-1]), 3),
            "vo_accepted": ekf.vo_accepted,
            "vo_rejected": ekf.vo_rejected,
            "mean_nis": round(float(np.mean(nis_arr)), 3),
            "pass_gate": bool(max_drift <= spec["pass_max_drift_m"]),
        }

    return {
        "id": spec["id"],
        "title": spec["title"],
        "pass_max_drift_m": spec["pass_max_drift_m"],
        "outlier_rejection_rate": round(outliers_rejected_gated / outliers_total, 4) if outliers_total > 0 else None,
        "estimators": out_est,
        "trajectories": {
            "t": t[::10].tolist(),  # 10 Hz downsample for plotting
            "gt_ne": pos_gt[::10, :2].tolist(),
            "imu_only_ne": est_pos["imu_only"][::10, :2].tolist(),
            "vo_ekf_ungated_ne": est_pos["vo_ekf_ungated"][::10, :2].tolist(),
            "vo_ekf_gated_ne": est_pos["vo_ekf_gated"][::10, :2].tolist(),
        },
    }


def benchmark_real_aerial_vo(mot_root: Path) -> dict:
    """Run PlanarOpticalFlowVO on real VisDrone2019-MOT UAV video (clean vs motion blur)."""
    scene = mot_root / "uav0000305_00000_v" / "img1"
    if not scene.exists():
        return {"skipped": True, "reason": f"{scene} not found"}

    imgs = sorted(scene.glob("*.jpg"))[:120]
    out = {}
    for mode in ("clean", "gimbal_blur_k13"):
        vo = PlanarOpticalFlowVO(downscale_width=640)
        inlier_ratios = []
        inlier_counts = []
        cpu_ms = []
        valid_frames = 0

        # Build 13px horizontal blur kernel for blur stress
        k = 13
        ker = np.zeros((k, k), dtype=np.float32)
        ker[k // 2, :] = 1.0 / k

        for idx, p in enumerate(imgs):
            im = cv2.imread(str(p))
            if mode == "gimbal_blur_k13" and (idx % 6 in (3, 4, 5)):
                im = cv2.filter2D(im, -1, ker)
            res = vo.step(im, altitude_m=45.0, yaw_rad=0.0, dt=1.0 / 30.0)
            if idx == 0:
                continue
            cpu_ms.append(res.cpu_ms)
            inlier_ratios.append(res.inlier_ratio)
            inlier_counts.append(res.num_inliers)
            if res.valid:
                valid_frames += 1

        out[mode] = {
            "frames": len(imgs) - 1,
            "valid_lock_rate": round(valid_frames / max(len(imgs) - 1, 1), 4),
            "mean_inliers": round(float(np.mean(inlier_counts)), 1),
            "mean_inlier_ratio": round(float(np.mean(inlier_ratios)), 4),
            "mean_cpu_ms": round(float(np.mean(cpu_ms)), 2),
            "p95_cpu_ms": round(float(np.percentile(cpu_ms, 95)), 2),
            "fps_cpu": round(1000.0 / max(float(np.mean(cpu_ms)), 1e-3), 1),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-json", type=Path, default=Path("runs/vv_report.json"))
    parser.add_argument(
        "--visdrone-mot-root",
        type=Path,
        default=Path("/Users/nalyvaiko/Src/personal/_lastLight/uav-last-mile-tracking/data/mot_val"),
    )
    args = parser.parse_args()

    traj = generate_patrol_trajectory(duration_s=90.0, hz=100)
    scenarios_out = []

    print("\n" + "=" * 114)
    print(f"{'Scenario':<28} {'Gate(m)':>7} {'IMU Max':>9} {'Ungated Max':>12} {'Gated Max':>10} {'Gated RMSE':>11} {'OutlRej':>8} {'Status':>8}")
    print("=" * 114)

    for idx, spec in enumerate(SCENARIO_SPECS):
        res = run_scenario(traj, spec, seed=42 + idx * 7)
        scenarios_out.append(res)
        imu_m = res["estimators"]["imu_only"]["max_drift_ne_m"]
        ung_m = res["estimators"]["vo_ekf_ungated"]["max_drift_ne_m"]
        gat_m = res["estimators"]["vo_ekf_gated"]["max_drift_ne_m"]
        gat_r = res["estimators"]["vo_ekf_gated"]["rmse_ne_m"]
        rej = f"{res['outlier_rejection_rate']*100:.0f}%" if res["outlier_rejection_rate"] is not None else "   -"
        status = "PASS" if res["estimators"]["vo_ekf_gated"]["pass_gate"] else "FAIL"
        print(
            f"{spec['id']:<28} {spec['pass_max_drift_m']:>7.1f} {imu_m:>8.2f}m {ung_m:>11.2f}m "
            f"{gat_m:>9.2f}m {gat_r:>10.2f}m {rej:>8} {status:>8}"
        )

    print("=" * 114)
    print("\nRunning real VisDrone2019-MOT aerial Optical-Flow VO benchmark...")
    real_vo = benchmark_real_aerial_vo(args.visdrone_mot_root)
    print(json.dumps(real_vo, indent=2))

    report = {
        "scenarios": scenarios_out,
        "real_aerial_vo_benchmark": real_vo,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2))
    print(f"\nSaved V&V report to {args.out_json}")


if __name__ == "__main__":
    main()
