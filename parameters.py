"""Standard notation for the physical constants. SI units, angles in radians."""
import math

# The pendulum (Panthéon, Paris)
g = 9.81           # m/s^2, measured g
L = 67.0           # m, wire length
m = 28.0           # kg, bob mass
R = 0.09           # m, bob radius (task 6)

# The Earth
Omega = 2 * math.pi / 86400          # rad/s, the brief's value
R_E = 6.371e6                        # m, Earth's radius
latitude = 48.846                    # degrees north, Panthéon
sigma = math.radians(90 - latitude)  # co-latitude, radians

# Air friction (task 6)
gamma_air = 0.25 * math.pi * R**2    # kg/m

# Worked out from the values above, never typed in by hand
omega0 = math.sqrt(g / L)            # rad/s, swing frequency
T0 = 2 * math.pi / omega0            # s, small-swing period (16.4 s)

# Constant centrifugal term, the ball's rest point (11.4 cm south)
c = Omega**2 * R_E * math.cos(sigma) * math.sin(sigma)   # m/s^2
REST = (L * c / math.sqrt(g**2 + c**2), 0.0)             # (x, y) in m
