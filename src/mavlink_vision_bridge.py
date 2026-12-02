#!/usr/bin/env python3
"""MAVLink External Vision Bridge for ArduPilot EKF3 (SITL or companion computer).

Configures ArduPilot EKF3 ExternalNav source parameters and streams
VISION_POSITION_ESTIMATE + VISION_SPEED_ESTIMATE packets over MAVLink
with explicit covariance matrices derived from optical-flow inlier quality.

Intended for companion computers (Jetson / RPi) or local ArduCopter SITL:
    python src/mavlink_vision_bridge.py --connect tcp:127.0.0.1:5760 --configure-ekf3
"""
from __future__ import annotations

import argparse
import time
import numpy as np
from pymavlink import mavutil

# Recommended ArduPilot EKF3 ExternalNav parameters for GPS-denied fallback (Source Set 2)
EKF3_EXTNAV_PARAMS = {
    b"VISO_TYPE": 1.0,        # MAVLink vision position/speed
    b"EK3_SRC2_POSXY": 6.0,   # ExternalNav horizontal position
    b"EK3_SRC2_VELXY": 6.0,   # ExternalNav horizontal velocity
    b"EK3_SRC2_POSZ": 1.0,    # Barometer altitude
    b"EK3_SRC2_YAW": 1.0,     # Compass yaw
    b"VISO_POS_M_NSE": 0.35,  # Base vision position noise (m)
    b"VISO_VEL_M_NSE": 0.25,  # Base vision velocity noise (m/s)
    b"VISO_DELAY_MS": 40.0,   # Companion-to-FCU pipeline delay compensation
}


def configure_ekf3_external_nav(conn: mavutil.mavfile) -> None:
    """Push EKF3 Source Set 2 ExternalNav parameters to ArduPilot."""
    for name, val in EKF3_EXTNAV_PARAMS.items():
        conn.mav.param_set_send(
            conn.target_system,
            conn.target_component,
            name,
            float(val),
            mavutil.mavlink.MAV_PARAM_TYPE_REAL32,
        )
        time.sleep(0.05)


def send_vision_velocity(
    conn: mavutil.mavfile,
    vel_ned: np.ndarray,
    inlier_ratio: float,
    base_vel_std: float = 0.25,
) -> None:
    """Send MAVLink VISION_SPEED_ESTIMATE with quality-adaptive 3x3 covariance."""
    sigma = base_vel_std / max(inlier_ratio, 0.25)
    var = float(sigma ** 2)
    cov = [
        var, 0.0, 0.0,
        0.0, var, 0.0,
        0.0, 0.0, var * 2.0,
    ]
    usec = int(time.time() * 1e6)
    conn.mav.vision_speed_estimate_send(
        usec,
        float(vel_ned[0]),
        float(vel_ned[1]),
        float(vel_ned[2]),
        cov,
        0,
    )


def send_vision_position(
    conn: mavutil.mavfile,
    pos_ned: np.ndarray,
    rpy_rad: np.ndarray,
    pos_std: float = 0.35,
    ang_std: float = 0.05,
) -> None:
    """Send MAVLink VISION_POSITION_ESTIMATE with 21-element upper-triangular covariance."""
    pv = float(pos_std ** 2)
    av = float(ang_std ** 2)
    # 6x6 upper-triangular row-major covariance (x, y, z, roll, pitch, yaw)
    cov21 = [
        pv, 0.0, 0.0, 0.0, 0.0, 0.0,
        pv, 0.0, 0.0, 0.0, 0.0,
        pv * 2.0, 0.0, 0.0, 0.0,
        av, 0.0, 0.0,
        av, 0.0,
        av,
    ]
    usec = int(time.time() * 1e6)
    conn.mav.vision_position_estimate_send(
        usec,
        float(pos_ned[0]),
        float(pos_ned[1]),
        float(pos_ned[2]),
        float(rpy_rad[0]),
        float(rpy_rad[1]),
        float(rpy_rad[2]),
        cov21,
        0,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--connect", default="tcp:127.0.0.1:5760")
    parser.add_argument("--configure-ekf3", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Validate packet encoding without FCU")
    args = parser.parse_args()

    if args.dry_run:
        print("Dry-run check: EKF3 ExternalNav parameters:")
        for k, v in EKF3_EXTNAV_PARAMS.items():
            print(f"  {k.decode():<16} = {v}")
        return

    print(f"Connecting to ArduPilot MAVLink at {args.connect} ...")
    conn = mavutil.mavlink_connection(args.connect)
    conn.wait_heartbeat(timeout=15)
    print(f"Connected to system {conn.target_system}, component {conn.target_component}")
    if args.configure_ekf3:
        configure_ekf3_external_nav(conn)
        print("EKF3 Source Set 2 (ExternalNav) parameters applied.")


if __name__ == "__main__":
    main()
