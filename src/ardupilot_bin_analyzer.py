#!/usr/bin/env python3
"""ArduPilot DataFlash (.BIN) EKF3 & Flight-Fault Automated Diagnostics Tool.

Parses real ArduCopter DataFlash .BIN logs via pymavlink and evaluates:
  - Flight duration, max altitude, mode transitions (GUIDED / LOITER / LAND / RTL)
  - EKF3 health & innovation test ratios (XKF4: SV velocity, SP position, SH height)
  - Vibration levels & clipping counts (VIBE: VibeX/Y/Z, Clip0/1/2)
  - Subsystem ERR codes (GPS failsafe, EKF failsafe, Radio, Battery)
  - Automated root-cause fault classification (PASS / WARN / FAIL)

Directly usable on real flight controller logs or ArduPilot SITL fault runs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from pymavlink import mavutil

# ArduPilot ERR subsystem IDs (AP_Logger / LogStructure.h)
ERR_SUBSYS = {
    2: "RADIO",
    3: "COMPASS",
    5: "RADIO_FAILSAFE",
    6: "BATTERY_FAILSAFE",
    11: "GPS",
    12: "CRASH_CHECK",
    16: "EKF_CHECK",
    17: "FAILSAFE_EKF",
    24: "EKF_PRIMARY",
}


def analyze_bin_log(bin_path: Path) -> dict:
    mlog = mavutil.mavlink_connection(str(bin_path))

    t0_us: int | None = None
    t1_us: int | None = None
    modes: list[dict] = []
    errs: list[dict] = []

    max_alt_m = 0.0
    max_vibe = {"x": 0.0, "y": 0.0, "z": 0.0}
    clip_total = 0
    max_ekf_innov = {"SV": 0.0, "SP": 0.0, "SH": 0.0, "SM": 0.0}
    ekf_breach_count = 0
    gps_min_sats: int | None = None
    gps_max_sats: int = 0
    gps_drop_events = 0
    prev_gps_ok = True

    msg_types = ["MODE", "ERR", "CTUN", "VIBE", "XKF4", "GPS"]
    while True:
        m = mlog.recv_match(type=msg_types)
        if m is None:
            break
        mt = m.get_type()
        us = getattr(m, "TimeUS", None)
        if us is not None:
            if t0_us is None:
                t0_us = int(us)
            t1_us = int(us)
        t_rel = round((int(us) - t0_us) / 1e6, 2) if (us is not None and t0_us is not None) else 0.0

        if mt == "MODE":
            modes.append({"t_s": t_rel, "mode": str(getattr(m, "Mode", ""))})
        elif mt == "ERR":
            subsys = int(getattr(m, "Subsys", 0))
            ecode = int(getattr(m, "ECode", 0))
            errs.append({
                "t_s": t_rel,
                "subsys_id": subsys,
                "subsys": ERR_SUBSYS.get(subsys, f"SUBSYS_{subsys}"),
                "ecode": ecode,
            })
        elif mt == "CTUN":
            alt = float(getattr(m, "Alt", 0.0))
            if alt > max_alt_m:
                max_alt_m = alt
        elif mt == "VIBE":
            vx, vy, vz = float(m.VibeX), float(m.VibeY), float(m.VibeZ)
            max_vibe["x"] = max(max_vibe["x"], vx)
            max_vibe["y"] = max(max_vibe["y"], vy)
            max_vibe["z"] = max(max_vibe["z"], vz)
            clip_total = max(
                clip_total,
                int(getattr(m, "Clip0", 0)) + int(getattr(m, "Clip1", 0)) + int(getattr(m, "Clip2", 0)),
            )
        elif mt == "XKF4":
            for k in ("SV", "SP", "SH", "SM"):
                val = abs(float(getattr(m, k, 0.0)))
                if val > max_ekf_innov[k]:
                    max_ekf_innov[k] = val
                if k in ("SV", "SP") and val >= 1.0:
                    ekf_breach_count += 1
        elif mt == "GPS":
            nsats = int(getattr(m, "NSats", 0))
            status = int(getattr(m, "Status", 0))
            gps_max_sats = max(gps_max_sats, nsats)
            if gps_min_sats is None or nsats < gps_min_sats:
                gps_min_sats = nsats
            gps_ok = status >= 3 and nsats >= 6
            if prev_gps_ok and not gps_ok:
                gps_drop_events += 1
            prev_gps_ok = gps_ok

    duration_s = round((t1_us - t0_us) / 1e6, 1) if (t0_us is not None and t1_us is not None) else 0.0
    peak_vibe = max(max_vibe.values())

    # Automated engineering diagnosis rules (ArduPilot EKF3 thresholds)
    findings: list[str] = []
    severity = "PASS"
    if gps_drop_events > 0 or any(e["subsys"] == "GPS" for e in errs):
        findings.append(f"GPS_LOSS_DETECTED (drops={gps_drop_events}, min_sats={gps_min_sats})")
        severity = "FAIL"
    if peak_vibe >= 30.0 or clip_total > 0:
        findings.append(f"HIGH_VIBRATION_OR_CLIPPING (peak={peak_vibe:.1f} m/s^2, clips={clip_total})")
        severity = "FAIL" if peak_vibe >= 60.0 or clip_total > 10 else "WARN"
    if max_ekf_innov["SP"] >= 1.0 or max_ekf_innov["SV"] >= 1.0:
        findings.append(
            f"EKF3_INNOVATION_BREACH (SP={max_ekf_innov['SP']:.2f}, SV={max_ekf_innov['SV']:.2f}, samples={ekf_breach_count})"
        )
        severity = "FAIL"
    if any(e["subsys"] in ("EKF_CHECK", "FAILSAFE_EKF") for e in errs):
        findings.append("EKF_FAILSAFE_TRIGGERED")
        severity = "FAIL"
    if not findings:
        findings.append("NOMINAL_FLIGHT (no EKF/GPS/vibration faults)")

    return {
        "file": bin_path.name,
        "duration_s": duration_s,
        "max_alt_m": round(max_alt_m, 2),
        "peak_vibe_ms2": {k: round(v, 2) for k, v in max_vibe.items()},
        "imu_clip_count": clip_total,
        "max_ekf4_innov": {k: round(v, 3) for k, v in max_ekf_innov.items()},
        "ekf_innov_breach_samples": ekf_breach_count,
        "gps_sats_range": [gps_min_sats, gps_max_sats],
        "gps_drop_events": gps_drop_events,
        "modes": modes,
        "errors": errs,
        "severity": severity,
        "findings": findings,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("logs", nargs="+", type=Path, help="Path(s) to ArduPilot .BIN files or directory")
    parser.add_argument("--out-json", type=Path, default=Path("runs/ardupilot_bin_diagnostics.json"))
    args = parser.parse_args()

    bin_files: list[Path] = []
    for p in args.logs:
        if p.is_dir():
            bin_files.extend(sorted(p.glob("*.BIN")))
        elif p.exists():
            bin_files.append(p)

    reports = []
    for bf in bin_files:
        rep = analyze_bin_log(bf)
        reports.append(rep)
        print(
            f"[{rep['severity']:<4}] {rep['file']} | {rep['duration_s']:>6.1f}s | "
            f"MaxAlt={rep['max_alt_m']:>5.1f}m | PeakVibe={max(rep['peak_vibe_ms2'].values()):>5.1f} | "
            f"XKF4 SP={rep['max_ekf4_innov']['SP']:.2f} SV={rep['max_ekf4_innov']['SV']:.2f} | "
            f"{'; '.join(rep['findings'])}"
        )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(reports, indent=2))
    print(f"Saved diagnostics to {args.out_json}")


if __name__ == "__main__":
    main()
