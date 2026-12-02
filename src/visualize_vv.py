#!/usr/bin/env python3
"""Generate dark-mode V&V plots for GPS-Denied ES-EKF + Real Aerial VO + ArduPilot BIN logs."""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_trajectory_comparison(vv_path: Path, out_path: Path) -> None:
    data = json.loads(vv_path.read_text())
    scenarios = {s["id"]: s for s in data["scenarios"]}

    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4), dpi=160)
    fig.patch.set_facecolor("#0b1120")

    chosen = [
        ("S2_gps_jamming_50s", "S2: 50s Full GPS Jamming\n(Pure IMU vs. VO+ES-EKF)"),
        ("S3_gps_jam_vo_outliers", "S3: GPS Jam + 8% Gross VO Outliers\n(Ungated Diverges vs. Chi2 Gated)"),
        ("S4_low_texture_over_water", "S4: GPS Jam + 10s Over-Water Drop\n(Adaptive R & Health Gate)"),
    ]

    for ax, (sid, title) in zip(axes, chosen):
        s = scenarios[sid]
        tr = s["trajectories"]
        gt = np.array(tr["gt_ne"])
        imu = np.array(tr["imu_only_ne"])
        ung = np.array(tr["vo_ekf_ungated_ne"])
        gat = np.array(tr["vo_ekf_gated_ne"])

        ax.set_facecolor("#111827")
        ax.grid(color="#1f2937", linestyle="--", linewidth=0.7)
        ax.plot(gt[:, 1], gt[:, 0], color="#f8fafc", linewidth=2.2, label="Ground Truth", zorder=4)
        ax.plot(imu[:, 1], imu[:, 0], color="#64748b", linewidth=1.4, linestyle=":", label="IMU Dead Reckoning", zorder=2)
        ax.plot(ung[:, 1], ung[:, 0], color="#f59e0b", linewidth=1.5, linestyle="--", label="VO+EKF (Ungated)", zorder=3)
        ax.plot(gat[:, 1], gat[:, 0], color="#10b981", linewidth=2.0, label="VO+ES-EKF (Gated)", zorder=5)

        est = s["estimators"]
        info = (
            f"Max Drift (50s Jam):\n"
            f"  IMU only : {est['imu_only']['max_drift_ne_m']:.1f} m\n"
            f"  Ungated  : {est['vo_ekf_ungated']['max_drift_ne_m']:.1f} m\n"
            f"  Gated    : {est['vo_ekf_gated']['max_drift_ne_m']:.2f} m"
        )
        ax.text(
            0.52, 0.04, info, transform=ax.transAxes, fontsize=8.5,
            family="monospace", color="#e5e7eb",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#0f172a", edgecolor="#334155", alpha=0.94),
            zorder=10,
        )
        ax.set_title(title, fontsize=10.8, fontweight="bold", color="#f8fafc", pad=8)
        ax.set_xlabel("East (m)", fontsize=9.5, color="#cbd5e1")
        ax.set_ylabel("North (m)", fontsize=9.5, color="#cbd5e1")
        ax.set_aspect("equal", adjustable="datalim")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.965))
    fig.suptitle(
        "GPS-Denied UAV Navigation: 9-State ES-EKF with Optical-Flow VO & Mahalanobis Innovation Gating",
        fontsize=13, fontweight="bold", color="#ffffff", y=0.995
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.91])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved trajectory comparison: {out_path}")


def plot_scenario_scorecard(vv_path: Path, out_path: Path) -> None:
    data = json.loads(vv_path.read_text())
    scenarios = data["scenarios"]

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(13, 5.8), dpi=160)
    fig.patch.set_facecolor("#0b1120")
    ax.set_facecolor("#111827")
    ax.grid(axis="y", color="#1f2937", linestyle="--", linewidth=0.8, zorder=0)

    labels = [s["id"].replace("_", "\n", 1) for s in scenarios]
    x = np.arange(len(scenarios))
    w = 0.25

    imu_v = [s["estimators"]["imu_only"]["max_drift_ne_m"] for s in scenarios]
    ung_v = [s["estimators"]["vo_ekf_ungated"]["max_drift_ne_m"] for s in scenarios]
    gat_v = [s["estimators"]["vo_ekf_gated"]["max_drift_ne_m"] for s in scenarios]
    gates = [s["pass_max_drift_m"] for s in scenarios]

    b1 = ax.bar(x - w, imu_v, w, label="IMU Dead Reckoning", color="#64748b", zorder=3)
    b2 = ax.bar(x, ung_v, w, label="VO + ES-EKF (Ungated)", color="#f59e0b", zorder=3)
    b3 = ax.bar(x + w, gat_v, w, label="VO + ES-EKF (Mahalanobis Gated)", color="#10b981", zorder=3)

    for i, g in enumerate(gates):
        ax.plot([i - 0.38, i + 0.38], [g, g], color="#ef4444", linestyle="--", linewidth=1.8, zorder=5,
                label="V&V Pass Gate" if i == 0 else None)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0, h * 1.05 + 0.2,
                f"{h:.1f}m", ha="center", va="bottom", fontsize=7.8, color="#e5e7eb", fontweight="bold"
            )

    ax.set_yscale("log")
    ax.set_ylim(0.3, max(imu_v + ung_v) * 2.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9, color="#e5e7eb")
    ax.set_ylabel("Max Horizontal Drift During GPS Denial (m, log scale)", fontsize=10, color="#cbd5e1")
    ax.set_title(
        "Automated 6-Scenario Fault-Injection V&V Scorecard (Lower = Better, Dashed Red = Safety Gate)",
        fontsize=12.5, fontweight="bold", color="#ffffff", pad=12
    )
    ax.legend(loc="upper left", frameon=True, facecolor="#0f172a", edgecolor="#334155", fontsize=9.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved V&V scorecard: {out_path}")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    vv_path = root / "runs" / "vv_report.json"
    plot_trajectory_comparison(vv_path, root / "assets" / "01_gps_denied_trajectories.png")
    plot_scenario_scorecard(vv_path, root / "assets" / "02_fault_injection_scorecard.png")


if __name__ == "__main__":
    main()
