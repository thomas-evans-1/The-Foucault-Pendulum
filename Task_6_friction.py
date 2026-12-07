"""
Task 6: how long can the pendulum swing before air friction makes the
amplitude too small to read?
  * equation (4), corrected, with the brief's friction -(gamma/m)|x_dot|x_dot
  * gamma = 0.25*pi*R^2 with R = 0.09 m (gamma_air in parameters.py)
  * the supplied 4th order Runge-Kutta solver (ODE_RK4)
"""
import math
import matplotlib.pyplot as plt
import ODE_RK4
from parameters import *
from equations import eq4

gamma = gamma_air              # kg/m, air friction (task 6)

A0 = 3.0                       # m, initial amplitude (task 5 uses 3 m)
A_MIN = 0.57                   # m, "too small": 1 cm reading -> 1 degree
t0 = 0
t_end = 12 * 3600              # s, how long to run
dt = 0.05                      # s, RK4 step (the period is about 16.4 s)
fig_dt = 0.1                   # s, keep a point every 0.1 s

# Release from rest, A0 south of the rest point.
V0 = [REST[0] + A0, 0, REST[1], 0]

print("solving equation (4) ...")
t_list, V_list = ODE_RK4.runge_kutta_2nd_order_system(
    lambda t, V: eq4(t, V, gamma), V0, t0, t_end, dt, fig_dt
)

times = [t / 3600 for t in t_list]       # hours
xs = [V[0] for V in V_list]
ys = [V[2] for V in V_list]
distance = [math.hypot(x - REST[0], y - REST[1]) for x, y in zip(xs, ys)]


# The turning points: local maxima of distance(t).
amp_times, amplitude = [], []
for i in range(1, len(distance) - 1):
    if distance[i - 1] < distance[i] >= distance[i + 1]:
        amp_times.append(times[i])
        amplitude.append(distance[i])


def first_time_below(level):
    """First time (h) the amplitude is below `level`, or None if never."""
    for t_h, a in zip(amp_times, amplitude):
        if a < level:
            return t_h
    return None


print(f"gamma = {gamma:.4e} kg/m, rest point = ({100 * REST[0]:.2f} cm, {REST[1]:.0f})")
print(f"amplitude after the first swing: {amplitude[0]:.3f} m")
t_half = first_time_below(amplitude[0] / 2)
t_min = first_time_below(A_MIN)
print(f"amplitude halves after {t_half:.2f} h")
print(f"amplitude falls below {A_MIN} m after {t_min:.2f} h" if t_min
      else f"amplitude still above {A_MIN} m at {t_end / 3600:.0f} h")

fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
ax[0].plot(times, distance, lw=0.3)
ax[0].set_ylabel("distance [m]")
ax[0].set_title("distance of the bob from its rest point, equation (4)")
ax[1].plot(amp_times, amplitude, label="amplitude (turning points)")
ax[1].axhline(A_MIN, color="gray", lw=0.8, ls=":", label=f"A_min = {A_MIN} m")
ax[1].set_xlabel("time [h]"); ax[1].set_ylabel("amplitude [m]"); ax[1].legend()
plt.tight_layout()
plt.savefig("figures/task6_friction.pdf", bbox_inches="tight")
plt.show()
