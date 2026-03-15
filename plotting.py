import numpy as np
import matplotlib.pyplot as plt
from trajectory import forward_kinematics, circular_cartesian

# Grafik stili
plt.rc("font", size=10)
plt.rc("axes", labelsize=11, titlesize=12)
plt.rc("legend", fontsize=9)


def _end_effector_positions(theta):
    # theta (N,2) -> (N,2) xy uç nokta konumları
    n = len(theta)
    xy = np.zeros((n, 2))
    for i in range(n):
        xy[i] = forward_kinematics(theta[i])
    return xy


def _reference_circle_xy(t):
    pos, _, _ = circular_cartesian(t)
    return pos[:, 0], pos[:, 1]


def plot_trajectory_tracking(results):
    r = results["high_gain"]
    t, theta = r["t"], r["theta"]
    xy_actual = _end_effector_positions(theta)
    x_ref, y_ref = _reference_circle_xy(t)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(x_ref, y_ref, "b--", label="Reference (circle)", linewidth=1.5)
    ax.plot(xy_actual[:, 0], xy_actual[:, 1], "r-", label="Actual end-effector", linewidth=1)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("Trajectory Tracking: X-Y Plane")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal")
    ax.set_xlim(-0.2, 1.4)
    ax.set_ylim(-0.8, 0.8)
    plt.tight_layout()
    plt.savefig("fig_trajectory_tracking.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_tracking_error(results):
    r = results["high_gain"]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(r["t"], r["e"][:, 0], "b-", label=r"$e_1$ (joint 1)")
    ax.plot(r["t"], r["e"][:, 1], "r-", label=r"$e_2$ (joint 2)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Error (rad)")
    ax.set_title("Tracking Error")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("fig_tracking_error.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_torque(results):
    r = results["high_gain"]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(r["t"], r["tau"][:, 0], "b-", label=r"$\tau_1$")
    ax.plot(r["t"], r["tau"][:, 1], "r-", label=r"$\tau_2$")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Torque (Nm)")
    ax.set_title("Joint Torques")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("fig_torque.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_gain_comparison(results):
    low, high = results["low_gain"], results["high_gain"]
    t = low["t"]
    fig, axes = plt.subplots(2, 1, figsize=(6, 5), sharex=True)
    ax1, ax2 = axes[0], axes[1]
    ax1.plot(t, low["e"][:, 0], "b-", alpha=0.8, label="Low gain, $e_1$")
    ax1.plot(t, low["e"][:, 1], "b--", alpha=0.8, label="Low gain, $e_2$")
    ax1.plot(t, high["e"][:, 0], "r-", alpha=0.8, label="High gain, $e_1$")
    ax1.plot(t, high["e"][:, 1], "r--", alpha=0.8, label="High gain, $e_2$")
    ax1.set_ylabel("Error (rad)")
    ax1.set_title("Gain Comparison: Tracking Error")
    ax1.legend(loc="best", ncol=2, fontsize=8)
    ax1.grid(True, alpha=0.3)
    ax2.plot(t, low["tau"][:, 0], "b-", alpha=0.8, label="Low gain, $\\tau_1$")
    ax2.plot(t, low["tau"][:, 1], "b--", alpha=0.8, label="Low gain, $\\tau_2$")
    ax2.plot(t, high["tau"][:, 0], "r-", alpha=0.8, label="High gain, $\\tau_1$")
    ax2.plot(t, high["tau"][:, 1], "r--", alpha=0.8, label="High gain, $\\tau_2$")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Torque (Nm)")
    ax2.set_title("Gain Comparison: Joint Torques")
    ax2.legend(loc="best", ncol=2, fontsize=8)
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("fig_gain_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()
