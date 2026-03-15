# 2-DoF Planar Robot Arm – Computed Torque Control

This project presents the modeling, control and simulation of a **2-Degree-of-Freedom (2-DoF) planar RR robot manipulator**.  
The main objective is to implement **Computed Torque Control (CTC)** and evaluate the trajectory tracking performance of the robot.

The robot follows a **circular trajectory in Cartesian space**, which is converted into joint-space references through **inverse kinematics**. The dynamic equations are derived using the **Lagrange formulation**.

---

## Project Structure

---

# Robot Model

The manipulator is a **2-link planar RR robot**.

Parameters used in the simulation:

| Parameter | Value |
|--------|------|
| Link lengths | L1 = L2 = 1 m |
| Link masses | m1 = m2 = 1 kg |
| Gravity | g = 9.81 m/s² |
| Center of mass | Lc1 = Lc2 = 0.5 m |

The forward kinematics is given by:

\[
x = L_1 cos(\theta_1) + L_2 cos(\theta_1 + \theta_2)
\]

\[
y = L_1 sin(\theta_1) + L_2 sin(\theta_1 + \theta_2)
\]

The dynamic model is expressed as:

\[
M(q)\ddot{q} + C(q,\dot{q})\dot{q} + G(q) = \tau
\]

---

# Control Method

The controller used is **Computed Torque Control (Inverse Dynamics Control)**.

Control law:

\[
\tau = M(q)(\ddot{q}_d + K_p e + K_d \dot{e}) + C(q,\dot{q})\dot{q} + G(q)
\]

where

- \( e = q_d - q \)
- \( \dot{e} = \dot{q}_d - \dot{q} \)

This approach compensates nonlinear dynamics and results in a **linear error dynamics**:

\[
\ddot{e} + K_d \dot{e} + K_p e = 0
\]

---

# Trajectory

The robot follows a **circular trajectory** in Cartesian space.

Trajectory parameters:

- Radius: **0.5 m**
- Center: **(0.5 , 0.5)**
- Angular velocity: **0.5 rad/s**

Inverse kinematics and Jacobian are used to compute:

- joint positions
- joint velocities
- joint accelerations

---

# Simulation

Simulation is performed in Python using:

- **NumPy**
- **SciPy**
- **Matplotlib**

The simulation produces three plots:

1. **Joint trajectory tracking**
2. **Tracking error**
3. **Joint torques**

Example output:

```
robot_performans_analizi.png
```

---

# Installation

Clone the repository:

```bash
git clone https://github.com/username/robot-computed-torque.git
cd robot-computed-torque
