"""
Follows the brief:
  * friction -(gamma/m)|x_dot|x_dot applied component by component
  * gamma = 0.25*pi*R^2 with R = 0.09 m (task 6). The brief writes a minus
    sign in front; we drop it, since the equations already carry one.
  * 4th order Runge-Kutta, as in the supplied program
Except: equation (4) is used in its corrected form (prefactor 1/L^2,
coefficients (L^2 - x^2) and x*y), because as printed it does not reduce to
equation (3) when Omega = gamma = 0.
"""
import math
import matplotlib.pyplot as plt

# ===================== 1. parameters =====================
g = 9.81                       # m/s^2
L = 67.0                       # m
m = 28.0                       # kg
R = 0.09                       # m, sphere radius (task 6)
gamma = 0.25 * math.pi * R**2  # kg/m, fiction coeff
k = gamma / m                  # 1/m, friction per unit mass
Omega = 2 * math.pi / 86400    # rad/s
R_E = 6.371e6                  # m, Earth's radius
latitude = 48.846              # deg, Paris (Pantheon)
sigma = math.radians(90 - latitude)      # co-latitude
cs, ss = math.cos(sigma), math.sin(sigma)
c = Omega**2 * R_E * cs * ss   # m/s^2, the constant centrifugal term in Eq_x

A0 = 3.0                       # m, initial amplitude (task 5 uses 3 m)
T_END = 12 * 3600              # s, how long to run
DT = 0.05                      # s, RK4 step (the period is about 16.4 s)
A_MIN = 0.57                   # m, "too small": 1 cm reading -> 1 degree

# Rest point: where the bob can hang still. Put all velocities and
# accelerations to zero in equation (4) with y = 0: Eq_x = c, Eq_z = -g, and
# x_ddot = 0 gives x / sqrt(L^2 - x^2) = c / g (string tilted by atan(c/g)).

REST = (L * c / math.sqrt(g * g + c * c), 0.0)    # (x, y) in metres



def eq4(state):
    """state = (x, y, x_dot, y_dot). Returns its time derivative
    (x_dot, y_dot, x_ddot, y_ddot): velocities and accelerations."""
    x, y, x_dot, y_dot = state
    z = -math.sqrt(L * L - x * x - y * y)          # bob hangs below the pivot
    z_dot = -(x * x_dot + y * y_dot) / z           # from x^2 + y^2 + z^2 = L^2
    Eq_x = 2 * Omega * cs * y_dot + c - k * abs(x_dot) * x_dot
    Eq_y = -2 * Omega * ss * z_dot - 2 * Omega * cs * x_dot - k * abs(y_dot) * y_dot
    Eq_z = 2 * Omega * ss * y_dot - g - k * abs(z_dot) * z_dot
    V = (x_dot * y - y_dot * x) ** 2 - L * L * (x_dot**2 + y_dot**2)  # = -z^2 |v|^2
    x_ddot = (Eq_x * (L * L - x * x) - Eq_y * x * y - Eq_z * x * z + x / z**2 * V) / L**2
    y_ddot = (Eq_y * (L * L - y * y) - Eq_x * x * y - Eq_z * y * z + y / z**2 * V) / L**2
    return (x_dot, y_dot, x_ddot, y_ddot)


def rk4_step(f, s, h):
    k1 = f(s)
    k2 = f(tuple(a + h / 2 * b for a, b in zip(s, k1)))
    k3 = f(tuple(a + h / 2 * b for a, b in zip(s, k2)))
    k4 = f(tuple(a + h * b for a, b in zip(s, k3)))
    return tuple(a + h / 6 * (b1 + 2 * b2 + 2 * b3 + b4)
                 for a, b1, b2, b3, b4 in zip(s, k1, k2, k3, k4))


# Release from rest, A0 south of the rest point. Keep every 2nd step (0.1 s).
state = (REST[0] + A0, REST[1], 0.0, 0.0)
t = 0.0
times, xs, ys = [0.0], [state[0]], [state[1]]
step = 0
print("solving equation (4) ...")
while t < T_END:
    state = rk4_step(eq4, state, DT)
    t += DT
    step += 1
    if step % 2 == 0:
        times.append(t / 3600)     # hours
        xs.append(state[0])
        ys.append(state[1])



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
      else f"amplitude still above {A_MIN} m at {T_END / 3600:.0f} h")

fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
ax[0].plot(times, distance, lw=0.3)
ax[0].set_ylabel("distance [m]")
ax[0].set_title("distance of the bob from its rest point, equation (4)")
ax[1].plot(amp_times, amplitude, label="amplitude (turning points)")
ax[1].axhline(A_MIN, color="gray", lw=0.8, ls=":", label=f"A_min = {A_MIN} m")
ax[1].set_xlabel("time [h]"); ax[1].set_ylabel("amplitude [m]"); ax[1].legend()
plt.tight_layout()
plt.savefig("task6_brief.png", dpi=150)
plt.show()
