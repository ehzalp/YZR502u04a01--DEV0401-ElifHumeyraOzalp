import numpy as np

# -----------------------------
# Robot Parametreleri
# -----------------------------
L1 = 1.0   # 1. bağlantı uzunluğu (m)
L2 = 1.0   # 2. bağlantı uzunluğu (m)

m1 = 1.0   # 1. bağlantı kütlesi (kg)
m2 = 1.0   # 2. bağlantı kütlesi (kg)

g = 9.81   # yerçekimi ivmesi (m/s^2)

# Kütle merkezleri (bağlantı ortasında)
Lc1 = 0.5
Lc2 = 0.5

# İnce çubuk atalet momentleri
I1 = (1 / 12) * m1 * L1**2
I2 = (1 / 12) * m2 * L2**2


def get_dynamics(q, dq):
    """
    2-DoF düzlemsel RR robotun dinamik terimlerini döndürür.

    Parametreler
    ------------
    q : ndarray, shape (2,)
        [q1, q2] mafsal açıları (rad)
    dq : ndarray, shape (2,)
        [dq1, dq2] mafsal hızları (rad/s)

    Dönenler
    --------
    M : ndarray, shape (2,2)
        Kütle matrisi
    C : ndarray, shape (2,2)
        Coriolis/merkezkaç matrisi
    G : ndarray, shape (2,)
        Yerçekimi vektörü
    """
    q1, q2 = q
    dq1, dq2 = dq

    # -----------------------------
    # 1) Kütle Matrisi M(q)
    # -----------------------------
    M11 = I1 + I2 + m1 * Lc1**2 + m2 * (L1**2 + Lc2**2 + 2 * L1 * Lc2 * np.cos(q2))
    M12 = I2 + m2 * (Lc2**2 + L1 * Lc2 * np.cos(q2))
    M21 = M12
    M22 = I2 + m2 * Lc2**2

    M = np.array([
        [M11, M12],
        [M21, M22]
    ])

    # -----------------------------
    # 2) Coriolis / Merkezkaç Matrisi C(q, dq)
    # -----------------------------
    H = m2 * L1 * Lc2 * np.sin(q2)

    C = np.array([
        [-H * dq2, -H * (dq1 + dq2)],
        [ H * dq1, 0.0]
    ])

    # -----------------------------
    # 3) Yerçekimi Vektörü G(q)
    # -----------------------------
    G1 = m1 * g * Lc1 * np.cos(q1) + m2 * g * (L1 * np.cos(q1) + Lc2 * np.cos(q1 + q2))
    G2 = m2 * g * Lc2 * np.cos(q1 + q2)

    G = np.array([G1, G2])

    return M, C, G