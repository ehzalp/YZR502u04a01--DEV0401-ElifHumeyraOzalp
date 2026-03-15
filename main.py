import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

from get_dynamics import get_dynamics, L1, L2
from controller import compute_torque


# --------------------------------------------------
# 1) Simülasyon Ayarları
# --------------------------------------------------
t0 = 0.0
tf = 10.0
num_points = 1000
t_eval = np.linspace(t0, tf, num_points)

# İki farklı kazanç denemek istersen bunları değiştirebilirsin
Kp = np.diag([100.0, 100.0])
Kd = np.diag([15.0, 15.0])


# --------------------------------------------------
# 2) Yardımcı Fonksiyonlar
# --------------------------------------------------
def inverse_kinematics(x, y, elbow_up=False):
    """
    2-DoF düzlemsel RR robot için ters kinematik.
    """
    r2 = x**2 + y**2
    cos_q2 = (r2 - L1**2 - L2**2) / (2 * L1 * L2)

    # Sayısal taşmaları önlemek için sınırlandırma
    cos_q2 = np.clip(cos_q2, -1.0, 1.0)

    sin_q2_mag = np.sqrt(1.0 - cos_q2**2)
    sin_q2 = -sin_q2_mag if elbow_up else sin_q2_mag

    q2 = np.arctan2(sin_q2, cos_q2)

    k1 = L1 + L2 * np.cos(q2)
    k2 = L2 * np.sin(q2)
    q1 = np.arctan2(y, x) - np.arctan2(k2, k1)

    return np.array([q1, q2])


def jacobian(q):
    """
    Uç-efektör Jacobian matrisi
    """
    q1, q2 = q

    J11 = -L1 * np.sin(q1) - L2 * np.sin(q1 + q2)
    J12 = -L2 * np.sin(q1 + q2)
    J21 =  L1 * np.cos(q1) + L2 * np.cos(q1 + q2)
    J22 =  L2 * np.cos(q1 + q2)

    return np.array([
        [J11, J12],
        [J21, J22]
    ])


def forward_kinematics(q):
    """
    Mafsal açılarına göre uç-efektör konumu
    """
    q1, q2 = q

    x = L1 * np.cos(q1) + L2 * np.cos(q1 + q2)
    y = L1 * np.sin(q1) + L2 * np.sin(q1 + q2)

    return np.array([x, y])


def get_reference(t, elbow_up=False):
    """
    Kartezyen uzayda dairesel referans üretir,
    sonra ters kinematik ile eklem uzayına çevirir.

    Çember:
        merkez = (0.5, 0.5)
        yarıçap = 0.5
    """
    R = 0.5
    xc = 0.5
    yc = 0.5
    w = 1.0  # açısal hız

    # Uç-efektör referansı
    x = xc + R * np.cos(w * t)
    y = yc + R * np.sin(w * t)

    dx = -R * w * np.sin(w * t)
    dy =  R * w * np.cos(w * t)

    ddx = -R * w**2 * np.cos(w * t)
    ddy = -R * w**2 * np.sin(w * t)

    q_d = inverse_kinematics(x, y, elbow_up=elbow_up)

    # Jacobian üzerinden hız hesabı
    J = jacobian(q_d)
    vel_cart = np.array([dx, dy])

    # Tekillik civarında daha güvenli olsun diye solve kullanıyoruz
    dq_d = np.linalg.solve(J, vel_cart)

    # İvme hesabı için küçük fark yaklaşımı kullanalım
    dt_small = 1e-4

    x_next = xc + R * np.cos(w * (t + dt_small))
    y_next = yc + R * np.sin(w * (t + dt_small))
    q_next = inverse_kinematics(x_next, y_next, elbow_up=elbow_up)
    J_next = jacobian(q_next)

    dx_next = -R * w * np.sin(w * (t + dt_small))
    dy_next =  R * w * np.cos(w * (t + dt_small))
    vel_cart_next = np.array([dx_next, dy_next])

    dq_next = np.linalg.solve(J_next, vel_cart_next)

    ddq_d = (dq_next - dq_d) / dt_small

    pos_cart = np.array([x, y])
    vel_cart = np.array([dx, dy])
    acc_cart = np.array([ddx, ddy])

    return q_d, dq_d, ddq_d, pos_cart, vel_cart, acc_cart


# --------------------------------------------------
# 3) Dinamik Sistem
# --------------------------------------------------
def robot_system(t, state):
    q = state[:2]
    dq = state[2:]

    q_d, dq_d, ddq_d, _, _, _ = get_reference(t)

    tau = compute_torque(q, dq, q_d, dq_d, ddq_d, Kp, Kd)

    M, C, G = get_dynamics(q, dq)

    # M(q) ddq = tau - C(q,dq)dq - G(q)
    ddq = np.linalg.solve(M, tau - C @ dq - G)

    return np.concatenate((dq, ddq))


# --------------------------------------------------
# 4) Başlangıç Durumu
# --------------------------------------------------
# Başlangıcı referansla aynı alıyoruz ki başlangıçta büyük sıçrama olmasın
q_d0, dq_d0, _, _, _, _ = get_reference(t0)
state0 = np.array([q_d0[0], q_d0[1], dq_d0[0], dq_d0[1]])


# --------------------------------------------------
# 5) Simülasyonu Çalıştır
# --------------------------------------------------
sol = solve_ivp(
    robot_system,
    [t0, tf],
    state0,
    t_eval=t_eval,
    method="LSODA",
    rtol=1e-7,
    atol=1e-9
)

t = sol.t
q_real = sol.y[:2].T
dq_real = sol.y[2:].T


# --------------------------------------------------
# 6) Referansları ve Torkları Kaydet
# --------------------------------------------------
q_d_all = []
dq_d_all = []
ddq_d_all = []
ee_ref_all = []
ee_real_all = []
errors = []
torques = []

for i, ti in enumerate(t):
    q_d, dq_d, ddq_d, pos_ref, _, _ = get_reference(ti)

    q_d_all.append(q_d)
    dq_d_all.append(dq_d)
    ddq_d_all.append(ddq_d)
    ee_ref_all.append(pos_ref)

    q_now = q_real[i]
    dq_now = dq_real[i]

    ee_real = forward_kinematics(q_now)
    ee_real_all.append(ee_real)

    e = q_d - q_now
    errors.append(e)

    tau = compute_torque(q_now, dq_now, q_d, dq_d, ddq_d, Kp, Kd)
    torques.append(tau)

q_d_all = np.array(q_d_all)
dq_d_all = np.array(dq_d_all)
ddq_d_all = np.array(ddq_d_all)
ee_ref_all = np.array(ee_ref_all)
ee_real_all = np.array(ee_real_all)
errors = np.array(errors)
torques = np.array(torques)


# --------------------------------------------------
# 7) Grafikler
# --------------------------------------------------
plt.figure(figsize=(14, 12))

# --- Grafik 1: Mafsal takibi ---
plt.subplot(3, 1, 1)
plt.plot(t, q_d_all[:, 0], 'r--', linewidth=2, label='İstenen q1')
plt.plot(t, q_real[:, 0], 'b-', linewidth=1.8, label='Gerçek q1')
plt.plot(t, q_d_all[:, 1], 'g--', linewidth=2, label='İstenen q2')
plt.plot(t, q_real[:, 1], 'm-', linewidth=1.8, label='Gerçek q2')
plt.title('2-DoF Robot Yörünge Takibi')
plt.ylabel('Açı (rad)')
plt.legend()
plt.grid(True)

# --- Grafik 2: Takip hataları ---
plt.subplot(3, 1, 2)
plt.plot(t, errors[:, 0], 'b-', linewidth=1.8, label='Hata Mafsal 1')
plt.plot(t, errors[:, 1], 'm-', linewidth=1.8, label='Hata Mafsal 2')
plt.title('Takip Hataları (e = qd - q)')
plt.ylabel('Hata (rad)')
plt.legend()
plt.grid(True)

# --- Grafik 3: Torklar ---
plt.subplot(3, 1, 3)
plt.plot(t, torques[:, 0], 'b-', linewidth=1.8, label='Tork Mafsal 1')
plt.plot(t, torques[:, 1], 'm-', linewidth=1.8, label='Tork Mafsal 2')
plt.title('Mafsallara Uygulanan Torklar')
plt.xlabel('Zaman (s)')
plt.ylabel('Tork (Nm)')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("robot_performans_analizi.png", dpi=300)
plt.show()


# --------------------------------------------------
# 8) İsteğe bağlı: Uç-efektör yörüngesi ayrı grafik
# --------------------------------------------------
plt.figure(figsize=(7, 7))
plt.plot(ee_ref_all[:, 0], ee_ref_all[:, 1], 'r--', linewidth=2, label='Referans Yörünge')
plt.plot(ee_real_all[:, 0], ee_real_all[:, 1], 'b-', linewidth=1.8, label='Gerçek Yörünge')
plt.xlabel('X (m)')
plt.ylabel('Y (m)')
plt.title('Uç-Efektör Yörünge Takibi')
plt.axis('equal')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()