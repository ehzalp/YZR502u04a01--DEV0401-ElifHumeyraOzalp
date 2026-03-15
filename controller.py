import numpy as np
from get_dynamics import get_dynamics


def compute_torque(q, dq, q_d, dq_d, ddq_d, Kp, Kd):
    """
    Hesaplanan tork kontrolü (Computed Torque Control)

    e   = q_d  - q
    de  = dq_d - dq

    tau = M(q) [ddq_d + Kp e + Kd de] + C(q,dq)dq + G(q)

    Parametreler
    ------------
    q, dq : ndarray, shape (2,)
        Gerçek mafsal konum ve hızları
    q_d, dq_d, ddq_d : ndarray, shape (2,)
        Referans mafsal konumu, hızı ve ivmesi
    Kp, Kd : ndarray, shape (2,2)
        Kazanç matrisleri

    Dönen
    -----
    tau : ndarray, shape (2,)
        Mafsallara uygulanacak kontrol torku
    """
    M, C, G = get_dynamics(q, dq)

    e = q_d - q
    de = dq_d - dq

    v = ddq_d + Kp @ e + Kd @ de
    tau = M @ v + C @ dq + G

    return tau