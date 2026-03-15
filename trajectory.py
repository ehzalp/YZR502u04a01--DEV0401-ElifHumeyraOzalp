import numpy as np

# Bağlantı uzunlukları ve dairesel yörünge parametreleri
L1, L2 = 1.0, 1.0
R = 0.5
XC, YC = 0.5, 0.5
OMEGA = 0.5


def forward_kinematics(q):
    """(q1, q2) -> (x, y) uç nokta konumu"""
    q1, q2 = q
    x = L1 * np.cos(q1) + L2 * np.cos(q1 + q2)
    y = L1 * np.sin(q1) + L2 * np.sin(q1 + q2)
    return np.array([x, y])


def inverse_kinematics(x, y, elbow_up=True):
    """(x, y) -> (q1, q2) ters kinematik"""
    d_sq = x**2 + y**2
    c2 = (d_sq - L1**2 - L2**2) / (2 * L1 * L2)
    c2 = np.clip(c2, -1.0, 1.0)

    s2_mag = np.sqrt(1.0 - c2**2)
    s2 = s2_mag if elbow_up else -s2_mag

    q2 = np.arctan2(s2, c2)

    k1 = L1 + L2 * np.cos(q2)
    k2 = L2 * np.sin(q2)
    q1 = np.arctan2(y, x) - np.arctan2(k2, k1)

    return np.array([q1, q2])


def jacobian(q):
    q1, q2 = q
    s1, c1 = np.sin(q1), np.cos(q1)
    s12, c12 = np.sin(q1 + q2), np.cos(q1 + q2)

    return np.array([
        [-L1 * s1 - L2 * s12, -L2 * s12],
        [ L1 * c1 + L2 * c12,  L2 * c12]
    ])


def jacobian_dot(q, dq):
    q1, q2 = q
    dq1, dq2 = dq

    c1, s1 = np.cos(q1), np.sin(q1)
    c12, s12 = np.cos(q1 + q2), np.sin(q1 + q2)

    return np.array([
        [-L1 * c1 * dq1 - L2 * c12 * (dq1 + dq2), -L2 * c12 * (dq1 + dq2)],
        [-L1 * s1 * dq1 - L2 * s12 * (dq1 + dq2), -L2 * s12 * (dq1 + dq2)]
    ])


def circular_cartesian(t):
    t = np.asarray(t)

    x = XC + R * np.cos(OMEGA * t)
    y = YC + R * np.sin(OMEGA * t)

    x_dot = -R * OMEGA * np.sin(OMEGA * t)
    y_dot =  R * OMEGA * np.cos(OMEGA * t)

    x_ddot = -R * OMEGA**2 * np.cos(OMEGA * t)
    y_ddot = -R * OMEGA**2 * np.sin(OMEGA * t)

    pos = np.column_stack([np.atleast_1d(x), np.atleast_1d(y)])
    vel = np.column_stack([np.atleast_1d(x_dot), np.atleast_1d(y_dot)])
    acc = np.column_stack([np.atleast_1d(x_ddot), np.atleast_1d(y_ddot)])

    return pos, vel, acc


def get_reference(t, elbow_up=True):
    t = np.asarray(t)
    scalar = np.isscalar(t) or (hasattr(t, "shape") and t.shape == ())

    if scalar:
        t = np.atleast_1d(t)

    pos, vel, acc = circular_cartesian(t)

    n = len(t)
    theta_d = np.zeros((n, 2))
    theta_dot_d = np.zeros((n, 2))
    theta_ddot_d = np.zeros((n, 2))

    for i in range(n):
        q_d = inverse_kinematics(pos[i, 0], pos[i, 1], elbow_up=elbow_up)
        J = jacobian(q_d)

        dq_d = np.linalg.solve(J, vel[i])
        J_dot = jacobian_dot(q_d, dq_d)
        ddq_d = np.linalg.solve(J, acc[i] - J_dot @ dq_d)

        theta_d[i] = q_d
        theta_dot_d[i] = dq_d
        theta_ddot_d[i] = ddq_d

    if scalar:
        return theta_d[0], theta_dot_d[0], theta_ddot_d[0]

    return theta_d, theta_dot_d, theta_ddot_d


def get_reference_at_time(t, elbow_up=True):
    """solve_ivp içinde tek bir t anı için referans üretir"""
    pos, vel, acc = circular_cartesian(np.asarray(t))

    x, y = pos.flat[0], pos.flat[1]
    q_d = inverse_kinematics(x, y, elbow_up=elbow_up)

    J = jacobian(q_d)
    dq_d = np.linalg.solve(J, vel.flat[:2])

    J_dot = jacobian_dot(q_d, dq_d)
    ddq_d = np.linalg.solve(J, acc.flat[:2] - J_dot @ dq_d)

    return q_d, dq_d, ddq_d