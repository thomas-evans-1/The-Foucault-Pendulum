"""All equations.

Every function takes V = [x, vx, y, vy] and returns [vx, ax, vy, ay],
the form ODE_RK4 expects. gamma = friction coefficient (0 = no friction).
"""
import numpy as np
from parameters import *


# Equation (1): small swings, no Earth rotation  (from Problem_2.py)
def eq1(t, V, gamma=0.0):
    x, vx, y, vy = V
    ax = -g / L * x - gamma / m * abs(vx) * vx
    ay = -g / L * y - gamma / m * abs(vy) * vy
    return np.array([vx, ax, vy, ay])


# Equation (3): any swing size, no Earth rotation  (from Problem_3_4.py)
def eq3(t, V, gamma=0.0):
    x, vx, y, vy = V

    z_squared = L**2 - x**2 - y**2
    if z_squared <= 0:
        raise ValueError("Pendulum is outside valid domain")

    velocity_term = (
        L**2 * (vx**2 + vy**2)
        - (x * vy - y * vx)**2
    ) / z_squared

    ax = (
        -x / L**2 * velocity_term
        - g / L**2 * x * np.sqrt(z_squared)
        - gamma / m * abs(vx) * vx
    )

    ay = (
        -y / L**2 * velocity_term
        - g / L**2 * y * np.sqrt(z_squared)
        - gamma / m * abs(vy) * vy
    )

    return np.array([vx, ax, vy, ay])


# Equation (4), corrected: any swing size, with Earth rotation  (from task5_precession.py)
def eq4(t, V, gamma=0.0):
    x, vx, y, vy = V

    # z terms
    z = -np.sqrt(L**2 - x**2 - y**2)
    vz = -(x * vx + y * vy) / z

    # Equation terms (as in the brief)
    Eq_x = 2 * Omega * np.cos(sigma) * vy + Omega**2 * R_E * np.cos(sigma) * np.sin(sigma) - gamma / m * abs(vx) * vx
    Eq_y = -2 * Omega * np.sin(sigma) * vz - 2 * Omega * np.cos(sigma) * vx - gamma / m * abs(vy) * vy
    Eq_z = 2 * Omega * np.sin(sigma) * vy - g - gamma / m * abs(vz) * vz

    # Accelerations (corrected equation (4))
    ax = 1 / L**2 * (Eq_x * (L**2 - x**2) - Eq_y * x * y - Eq_z * x * z + x / z**2 * ((vx * y - vy * x)**2 - L**2 * (vx**2 + vy**2)))
    ay = 1 / L**2 * (Eq_y * (L**2 - y**2) - Eq_x * x * y - Eq_z * y * z + y / z**2 * ((vx * y - vy * x)**2 - L**2 * (vx**2 + vy**2)))

    return np.array([vx, ax, vy, ay])


# Equation (5): small swings with Earth rotation (task 1 drops the centrifugal c)
def eq5(t, V, centrifugal=True):
    x, vx, y, vy = V
    ax = 2 * Omega * np.cos(sigma) * vy - g / L * x + (c if centrifugal else 0.0)
    ay = -2 * Omega * np.cos(sigma) * vx - g / L * y
    return np.array([vx, ax, vy, ay])
