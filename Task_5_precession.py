import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.signal import find_peaks

#Import Parameters and equations.

from parameters import *
from equations import eq4



# Initial Conditions - Small Occilations (3m)
# 3 m south of restpoint instead of [0,0]
u0 = [REST[0] + 3.0, 0, REST[1], 0]   


# Time 
t_max = 6 * 3600 # 6 hours
t_eval = np.linspace(0, t_max, 200000) 

# Solution
solution = solve_ivp(eq4, [0, t_max], u0, method="RK45", t_eval=t_eval, rtol=1e-9, atol=1e-11)

t = solution.t

# measured from the rest point
x = solution.y[0] - REST[0]   
y = solution.y[2] - REST[1]

# Direction of occisaltion at each truning point
r = np.sqrt(x**2 + y**2)
peaks, _ = find_peaks(r, distance=30)
angles = np.arctan2(y[peaks], x[peaks])
angles = np.unwrap(2 * angles) / 2
precession = angles - angles[0]
t_peaks = t[peaks]

t_h = t_peaks / 3600
angle = -np.degrees(precession)                        # clockwise, the way it turns in the north
theory = np.degrees(Omega * np.cos(sigma)) * 3600 * t_h  # equation (5): Omega cos(sigma) t

plt.figure(figsize=(6, 6))

plt.subplot(2, 1, 1)
plt.plot(t_h, angle, label="equation (4)")
plt.plot(t_h, theory, "k--", label="Ω cos σ")
plt.ylabel("Precession angle (degrees)")
plt.title("Foucault Pendulum Precession")
plt.legend()
plt.grid()

plt.subplot(2, 1, 2)
plt.plot(t_h, angle - theory)
plt.xlabel("Time (hours)")
plt.ylabel("Difference (degrees)")
plt.grid()

plt.tight_layout()
plt.savefig("figures/task5_precession.pdf", bbox_inches="tight")
plt.show()
