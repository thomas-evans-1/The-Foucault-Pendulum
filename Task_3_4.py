import numpy as np
import matplotlib.pyplot as plt
import ODE_RK4
from pathlib import Path
from scipy.signal import find_peaks


# ==================================================
# 1. Physical parameters
# ==================================================

from parameters import *
from equations import eq1, eq3, eq4
T_linear = T0

FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(exist_ok=True)


# ==================================================
# 2. Numerical parameters
# ==================================================

dt = 0.001
fig_dt = 0.01
t0 = 0
t_end = 100


# ==================================================
# 3. Nonlinear equations of motion (Equation 3)
# ==================================================

#Moved to Equation.py

# ==================================================
# 4. Small-amplitude analytical solution
# ==================================================

def analytical_solution(t, V0):

    x0, vx0, y0, vy0 = V0

    x = (
        x0 * np.cos(omega0 * t)
        + vx0 / omega0 * np.sin(omega0 * t)
    )

    y = (
        y0 * np.cos(omega0 * t)
        + vy0 / omega0 * np.sin(omega0 * t)
    )

    return x, y


# ==================================================
# 5. Numerical simulation
# ==================================================

def simulate(V0, duration=t_end):

    t_list, V_list = (
        ODE_RK4.runge_kutta_2nd_order_system(
            eq3, V0, t0, duration, dt, fig_dt
        )
    )

    t = np.array(t_list)
    V = np.array(V_list)

    # Include the initial condition in the results
    t = np.insert(t, 0, t0)
    V = np.vstack((V0, V))

    x = V[:, 0]
    vx = V[:, 1]
    y = V[:, 2]
    vy = V[:, 3]

    return t, x, vx, y, vy


# ==================================================
# 6. Calculate period using zero crossings
# ==================================================

def calculate_period(t, x):

    crossing_times = []

    for i in range(len(x) - 1):

        # Identify positive-to-negative zero crossings
        if x[i] >= 0 and x[i + 1] < 0:

            # Linear interpolation
            crossing = t[i] - x[i] * (
                t[i + 1] - t[i]
            ) / (x[i + 1] - x[i])

            crossing_times.append(crossing)

    if len(crossing_times) < 2:
        return np.nan

    return np.mean(np.diff(crossing_times))


# 7. Long simulation (hours) for Problem 4

def simulate_long(equation, V0, hours):
    """Like simulate(), but for runs lasting hours:
    any equation, and a bigger step (dt = 0.05 s)."""

    t_list, V_list = (
        ODE_RK4.runge_kutta_2nd_order_system(
            equation, V0, t0, hours * 3600, 0.05, 0.1
        )
    )

    t = np.array(t_list)
    V = np.array(V_list)

    return t, V[:, 0], V[:, 2]

# 8. Direction of the swing (as in Task_5_precession.py)


def plane_angle(t, x, y):
    """Angle (degrees, anticlockwise) the swing has turned,
    measured at each turning point."""

    r = np.sqrt(x**2 + y**2)
    peaks, _ = find_peaks(r, distance=30)

    angles = np.arctan2(y[peaks], x[peaks])
    angles = np.unwrap(2 * angles) / 2

    return t[peaks], np.degrees(angles - angles[0])



if __name__ == "__main__":

    # ==============================================
    # PROBLEM 3
    # Investigate the effect of amplitude on period
    # ==============================================

    angles_deg = np.array([
        1, 5, 10, 15, 20, 25, 30, 35,
        40, 45, 50, 55, 60, 65, 70, 75, 80
    ])

    angles_rad = np.radians(angles_deg)

    amplitudes = L * np.sin(angles_rad)

    periods = []

    print("\nPROBLEM 3")
    print("=" * 65)

    print(f"Small-amplitude period: {T_linear:.8f} s\n")

    print(
        f"{'Angle (deg)':>12}"
        f"{'Amplitude (m)':>16}"
        f"{'Period (s)':>15}"
        f"{'Increase (%)':>16}"
    )

    for angle, A in zip(angles_deg, amplitudes):

        V0 = [A, 0, 0, 0]

        t, x, vx, y, vy = simulate(V0)

        T = calculate_period(t, x)

        periods.append(T)

        increase = 100 * (T - T_linear) / T_linear

        print(
            f"{angle:12.1f}"
            f"{A:16.4f}"
            f"{T:15.6f}"
            f"{increase:16.6f}"
        )

    periods = np.array(periods)


    # ==============================================
    # Figure 1: Period against initial angle
    # ==============================================

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.plot(
        angles_deg,
        periods,
        "o-",
        label="Nonlinear model"
    )

    ax.axhline(
        T_linear,
        linestyle="--",
        color="black",
        label="Small-amplitude period"
    )

    ax.set_xlabel("Initial angle (degrees)", fontsize=14)
    ax.set_ylabel("Period (s)", fontsize=14)

    ax.tick_params(axis="both", labelsize=12)

    ax.grid(alpha=0.3)

    ax.legend(fontsize=14)

    fig.subplots_adjust(
        left=0.14,
        right=0.98,
        bottom=0.13,
        top=0.98
    )

    fig.savefig(
        FIG_DIR / "problem_3_period.pdf",
        bbox_inches="tight"
    )

    plt.show()


    # ==============================================
    # Figure 2: Small and large amplitude comparison
    # ==============================================

    comparison_angles = [5, 30, 60, 80]

    fig, axes = plt.subplots(
        2, 2, figsize=(10, 6),
        sharex=True, sharey=True
    )

    for ax, angle in zip(
        axes.flat, comparison_angles
    ):

        A = L * np.sin(np.radians(angle))

        V0 = [A, 0, 0, 0]

        t, x, vx, y, vy = simulate(V0)

        x_linear, y_linear = analytical_solution(t, V0)

        ax.plot(
            t, x / A,
            label="Nonlinear"
        )

        ax.plot(
            t, x_linear / A,
            "--",
            label="Small-amplitude"
        )

        ax.set_title(
            f"Initial angle = {angle} degrees"
        )

        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Normalised displacement")
        ax.grid(alpha=0.3)

    handles, labels = axes[0, 0].get_legend_handles_labels()

    fig.legend(
        handles, labels,
        loc="lower center",
        ncol=2
    )

    fig.tight_layout(rect=[0, 0.06, 1, 1])

    fig.savefig(
        FIG_DIR / "problem_3_displacements.pdf",
        bbox_inches="tight"
    )


    # ==============================================
    # PROBLEM 4
    # Investigate the specified initial conditions
    # ==============================================

    experiments = [
        ("Released from rest", [1, 0, 0, 0]),
        ("Initial velocity in both directions",
         [1, 0.1, 0, 0.1])
    ]

    results = []

    print("\nPROBLEM 4")
    print("=" * 65)

    for name, V0 in experiments:

        t, x, vx, y, vy = simulate(V0)

        x_linear, y_linear = analytical_solution(t, V0)

        T = calculate_period(t, x)

        difference = np.sqrt(
            (x - x_linear)**2
            + (y - y_linear)**2
        )

        results.append({
            "name": name,
            "V0": V0,
            "t": t,
            "x": x,
            "y": y,
            "x_linear": x_linear,
            "y_linear": y_linear,
            "difference": difference
        })

        print(f"\n{name}")
        print("-" * 50)

        print(f"Initial conditions: {V0}")

        print(f"Mean x-oscillation period: {T:.8f} s")

        print(
            f"Period difference: "
            f"{T - T_linear:.8e} s"
        )

        print(
            f"Maximum x displacement: "
            f"{np.max(np.abs(x)):.8f} m"
        )

        print(
            f"Maximum y displacement: "
            f"{np.max(np.abs(y)):.8f} m"
        )

        print(
            f"Maximum difference from linear model: "
            f"{np.max(difference):.8e} m"
        )


    # ==============================================
    # Figure 3: Problem 4 trajectories
    # ==============================================

    fig, axes = plt.subplots(
        1, 2, figsize=(8, 4.5),
        sharex=True, sharey=True
    )

    for i, (ax, result) in enumerate(
            zip(axes, results)
    ):

        ax.plot(
            result["x"],
            result["y"],
            linewidth=2,
            label="Nonlinear"
        )

        t_plot = np.linspace(0, T_linear, 1000)

        x_plot, y_plot = analytical_solution(
            t_plot, result["V0"]
        )

        ax.plot(
            x_plot,
            y_plot,
            "--",
            label="Small-amplitude"
        )

        ax.scatter(
            result["V0"][0],
            result["V0"][2],
            color="black",
            s=20,
            zorder=3
        )

        ax.set_title(
            f"({chr(97 + i)}) {result['name']}",
            fontsize=16
        )

        ax.set_xlabel("x (m)", fontsize=14)

        if i == 0:
            ax.set_ylabel("y (m)", fontsize=14)

        ax.tick_params(axis="both", labelsize=12)

        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-1.2, 1.2)
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles, labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=2,
        fontsize=14
    )

    fig.subplots_adjust(
        left=0.12,
        right=0.98,
        bottom=0.25,
        top=0.92,
        wspace=0.08
    )

    fig.savefig(
        FIG_DIR / "problem_4_trajectories.pdf",
        bbox_inches="tight"
    )

    plt.show()


    # ==============================================
    # Figure 4: Difference between models
    # ==============================================

    fig, ax = plt.subplots(figsize=(8, 4))

    for result in results:

        ax.plot(
            result["t"],
            result["difference"],
            label=result["name"]
        )

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Difference between models (m)")
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIG_DIR / "problem_4_model_difference.pdf",
        bbox_inches="tight"
    )

    plt.show()


    # Figure 5: Problem 4 over 10 hours, no Earth
    # Equation (1) against equation (3), push 0.1 m/s

    hours = 10
    V0 = [1, 0, 0, 0.1]

    t, x1, y1 = simulate_long(eq1, V0, hours)
    t, x3, y3 = simulate_long(eq3, V0, hours)

    # Airy estimate: (3/8) * omega0 * a * b / L^2, with a = 1 m, b = 0.1 / omega0
    airy = np.degrees(3 / 8 * omega0 * 1 * (0.1 / omega0) / L**2) * 3600

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    # (a) one swing at the start, and one after 10 hours
    first = t < T0
    last = t > t[-1] - T0

    axes[0].plot(x3[first], y3[first], color="gray", label="Start")
    axes[0].plot(x1[last], y1[last], "--", label=f"Equation (1) after {hours} h")
    axes[0].plot(x3[last], y3[last], label=f"Equation (3) after {hours} h")

    axes[0].set_xlabel("x (m)", fontsize=14)
    axes[0].set_ylabel("y (m)", fontsize=14)
    axes[0].set_xlim(-1.2, 1.2)
    axes[0].set_ylim(-1.2, 1.2)
    axes[0].set_aspect("equal")
    axes[0].set_title("(a) One swing", fontsize=16)
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=9)

    # (b) direction of the long axis against time
    for x, y, name in [(x1, y1, "Equation (1)"), (x3, y3, "Equation (3)")]:

        t_peaks, angle = plane_angle(t, x, y)
        rate = np.polyfit(t_peaks / 3600, angle, 1)[0]

        print(f"{name}: {rate:.3f} degrees per hour")

        axes[1].plot(t_peaks / 3600, angle, label=f"{name}: {rate:.2f}°/h")

    axes[1].plot([0, hours], [0, airy * hours], "k:", label=f"Airy estimate: {airy:.2f}°/h")

    print(f"Airy estimate: {airy:.3f} degrees per hour")

    axes[1].set_xlabel("Time (hours)", fontsize=14)
    axes[1].set_ylabel("Angle turned (degrees)", fontsize=14)
    axes[1].set_title("(b) No Earth, still turning", fontsize=16)
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=10)

    fig.tight_layout()

    fig.savefig(
        FIG_DIR / "task4_airy_no_earth.pdf",
        bbox_inches="tight"
    )

    plt.show()
