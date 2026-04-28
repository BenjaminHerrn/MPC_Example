"""
Minimal MPC example in Python
-----------------------------
This script demonstrates the basic implementation of a linear MPC
for a simple discrete-time system.

System:
    x(k+1) = A x(k) + B u(k)

State:
    x[0] = position
    x[1] = velocity

Input:
    u[0] = acceleration

"""

import numpy as np
import cvxpy as cp
import matplotlib.pyplot as plt


# ============================================================
# 1. Define the discrete-time system
# ============================================================

dt = 0.2  # sampling time [s]

# Discrete-time double integrator
A = np.array([
    [1.0, dt],
    [0.0, 1.0]
])

B = np.array([
    [0],
    [dt]
])

n_x = A.shape[0]  # number of states
n_u = B.shape[1]  # number of inputs


# ============================================================
# 2. Define MPC parameters
# ============================================================

N = 10  # prediction horizon

# State penalty:
# large weight on position, smaller weight on velocity
Q = np.diag([10.0, 1.0])

# Input penalty:
# penalizes large control actions
R = np.diag([0.1])

# Input constraints
u_min = -1.0
u_max =  1.0


# ============================================================
# 3. Define simulation parameters
# ============================================================

x0 = np.array([4.0, 0.0])   # initial state: far from the target
x_ref = np.array([0.0, 0.0])  # target state
n_steps = 30  # simulation length

# Storage for simulation results
x_history = [x0.copy()]
u_history = []

# Current state of the real system
x_current = x0.copy()


# ============================================================
# 4. Receding-horizon MPC loop
# ============================================================

for step in range(n_steps):

    # Decision variables of the optimization problem:
    # x[:, k] = predicted state at time k
    # u[:, k] = predicted input at time k
    x = cp.Variable((n_x, N + 1))
    u = cp.Variable((n_u, N))

    cost = 0
    constraints = []

    # The first predicted state must equal the measured current state
    constraints += [x[:, 0] == x_current]

    # Build the finite-horizon optimal control problem
    for k in range(N):
        # Cost function:
        # penalize deviation from reference and input usage
        cost += cp.quad_form(x[:, k] - x_ref, Q)
        cost += cp.quad_form(u[:, k], R)

        # System dynamics constraint
        constraints += [x[:, k + 1] == A @ x[:, k] + B @ u[:, k]]

        # Input constraints
        constraints += [u_min <= u[:, k], u[:, k] <= u_max]

    # Define and solve the optimization problem
    problem = cp.Problem(cp.Minimize(cost), constraints)
    problem.solve(solver=cp.OSQP, warm_start=True)

    # Check whether the solver found a solution
    if problem.status not in ["optimal", "optimal_inaccurate"]:
        raise RuntimeError(f"MPC problem could not be solved. Status: {problem.status}")

    # Receding horizon principle:
    # apply only the first control input of the optimal sequence
    u_applied = u[:, 0].value

    # Simulate the real system for one step
    x_current = A @ x_current + B @ u_applied

    # Store results
    x_history.append(x_current.copy())
    u_history.append(u_applied.item())


# ============================================================
# 5. Convert results to arrays for plotting
# ============================================================

x_history = np.array(x_history)
u_history = np.array(u_history)

time_x = np.arange(n_steps + 1) * dt
time_u = np.arange(n_steps) * dt


# ============================================================
# 6. Plot results
# ============================================================

plt.figure(figsize=(8, 4))
plt.plot(time_x, x_history[:, 0], label="position")
plt.plot(time_x, x_history[:, 1], label="velocity")
plt.axhline(0.0, linestyle="--", linewidth=1)
plt.xlabel("Time [s]")
plt.ylabel("States")
plt.title("State trajectories")
plt.legend()
plt.grid(True)

plt.figure(figsize=(8, 4))
plt.step(time_u, u_history, where="post", label="control input")
plt.axhline(u_min, linestyle="--", linewidth=1, label="input bounds")
plt.axhline(u_max, linestyle="--", linewidth=1)
plt.xlabel("Time [s]")
plt.ylabel("u")
plt.title("Control input")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()