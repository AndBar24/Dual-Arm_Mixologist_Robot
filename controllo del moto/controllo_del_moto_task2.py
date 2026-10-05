import numpy as np
import matplotlib.pyplot as plt

# --- 1. PARAMETRI FISICI E CINEMATICI (Dual-Arm 14-DOF) ---
d1, d3, d5, d7 = 0.10, 0.35, 0.35, 0.15
m_links = [1.2, 0.6, 1.8, 0.6, 1.2, 0.4, 0.5]
m_g = 0.30
m_s = 0.60  # Shaker pieno
m_payload_each = m_s / 2.0  # Ripartito sulle due mani
g0 = np.array([0, 0, -9.81])
Fv = np.diag([0.05] * 7)

kp_ctc, kd_ctc = 400.0, 40.0
dt = 0.005
time = np.arange(0, 5.0 + dt, dt)  # Sollevamento (2s) + Shaking (3s)
idx_transition = int(2.0 / dt)

# Postura iniziale bimanuale simmetrica
q_base = np.array([np.pi / 2, -np.pi / 4, 0, -np.pi / 2, 0, -np.pi / 4, 0])


def dh_matrix(a, alpha, d, theta):
    return np.array([
        [np.cos(theta), -np.sin(theta) * np.cos(alpha), np.sin(theta) * np.sin(alpha), a * np.cos(theta)],
        [np.sin(theta), np.cos(theta) * np.cos(alpha), -np.cos(theta) * np.sin(alpha), a * np.sin(theta)],
        [0, np.sin(alpha), np.cos(alpha), d],
        [0, 0, 0, 1]
    ])


def compute_kinematics(q):
    dh_table = [
        [0, -np.pi / 2, d1, q[0]], [0, np.pi / 2, 0, q[1]],
        [0, -np.pi / 2, d3, q[2]], [0, np.pi / 2, 0, q[3]],
        [0, -np.pi / 2, d5, q[4]], [0, np.pi / 2, 0, q[5]],
        [0, 0, d7, q[6]]
    ]
    T_curr = np.eye(4)
    frames = [T_curr]
    for row in dh_table:
        T_curr = T_curr @ dh_matrix(*row)
        frames.append(T_curr)
    return frames


def get_B_g_payload(q, mp):
    frames = compute_kinematics(q)
    B = np.zeros((7, 7))
    g_vec = np.zeros(7)

    for i in range(7):
        p_prev = frames[i][0:3, 3]
        p_curr = frames[i + 1][0:3, 3]
        p_li = (p_prev + p_curr) / 2.0
        J_P = np.zeros((3, 7))
        for j in range(i + 1):
            z_j = frames[j][0:3, 2]
            p_j = frames[j][0:3, 3]
            J_P[:, j] = np.cross(z_j, p_li - p_j)
        B += m_links[i] * (J_P.T @ J_P)
        g_vec -= m_links[i] * (J_P.T @ g0)

    # Contributo del carico utile all'end-effector
    p_e = frames[-1][0:3, 3]
    J_e = np.zeros((3, 7))
    for j in range(7):
        z_j = frames[j][0:3, 2]
        p_j = frames[j][0:3, 3]
        J_e[:, j] = np.cross(z_j, p_e - p_j)

    B += mp * (J_e.T @ J_e)
    g_vec -= mp * (J_e.T @ g0)
    B += np.diag([0.5, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05])
    return B, g_vec


def poly5(t, T):
    tau = t / T
    if tau > 1.0: tau = 1.0
    s = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
    ds = (30 * tau ** 2 - 60 * tau ** 3 + 30 * tau ** 4) / T
    dds = (60 * tau - 180 * tau ** 2 + 120 * tau ** 3) / T ** 2
    return s, ds, dds


# --- 2. GENERAZIONE RIFERIMENTI TASK 2 ---
q_d_left = np.zeros((len(time), 7))
qd_dot_left = np.zeros((len(time), 7))
qd_ddot_left = np.zeros((len(time), 7))

q_d_right = np.zeros((len(time), 7))
qd_dot_right = np.zeros((len(time), 7))
qd_ddot_right = np.zeros((len(time), 7))

# Spostamento di sollevamento e ampiezza shaking
lift_offset = np.array([0, 0, 0.15, 0, 0, 0, 0])
As = 0.03
fs = 2.0

for i, t in enumerate(time):
    if t <= 2.0:
        s, ds, dds = poly5(t, 2.0)
        q_d_left[i] = q_base + s * lift_offset
        qd_dot_left[i] = ds * lift_offset
        qd_ddot_left[i] = dds * lift_offset

        q_d_right[i] = q_base + s * lift_offset
        qd_dot_right[i] = ds * lift_offset
        qd_ddot_right[i] = dds * lift_offset
    else:
        # Shaking (oscillazione simmetrica)
        q_d_left[i] = q_base + lift_offset
        q_d_right[i] = q_base + lift_offset

        t_shk = t - 2.0
        # Aggiungiamo un'oscillazione sul giunto 3 o 4 per emulare lo shaking
        amp = 0.05
        q_d_left[i, 3] = q_base[3] + amp * np.sin(2 * np.pi * fs * t_shk)
        qd_dot_left[i, 3] = amp * 2 * np.pi * fs * np.cos(2 * np.pi * fs * t_shk)
        qd_ddot_left[i, 3] = -amp * (2 * np.pi * fs) ** 2 * np.sin(2 * np.pi * fs * t_shk)

        q_d_right[i, 3] = q_base[3] - amp * np.sin(2 * np.pi * fs * t_shk)
        qd_dot_right[i, 3] = -amp * 2 * np.pi * fs * np.cos(2 * np.pi * fs * t_shk)
        qd_ddot_right[i, 3] = amp * (2 * np.pi * fs) ** 2 * np.sin(2 * np.pi * fs * t_shk)

# --- 3. SIMULAZIONE CONTROLLO CTC BIX MANUALE ---
print("Simulazione Task 2 (Controllo CTC bimanuale)...")
q_l = q_base.copy()
q_dot_l = np.zeros(7)
q_r = q_base.copy()
q_dot_r = np.zeros(7)

err_l_hist, err_r_hist, ep_l_hist, ep_r_hist, delta_d_hist = [], [], [], [], []

for i, t in enumerate(time):
    # Braccio Sinistro
    Bl, g_l = get_B_g_payload(q_l, m_payload_each)
    el = q_d_left[i] - q_l
    el_dot = qd_dot_left[i] - q_dot_l
    y_l = qd_ddot_left[i] + kd_ctc * el_dot + kp_ctc * el
    tau_l = Bl @ y_l + g_l + Fv @ q_dot_l

    q_ddot_l = np.linalg.solve(Bl, tau_l - g_l - Fv @ q_dot_l)
    q_dot_l += q_ddot_l * dt
    q_l += q_dot_l * dt

    # Braccio Destro
    Br, g_r = get_B_g_payload(q_r, m_payload_each)
    er = q_d_right[i] - q_r
    er_dot = qd_dot_right[i] - q_dot_r
    y_r = qd_ddot_right[i] + kd_ctc * er_dot + kp_ctc * er
    tau_r = Br @ y_r + g_r + Fv @ q_dot_r

    q_ddot_r = np.linalg.solve(Br, tau_r - g_r - Fv @ q_dot_r)
    q_dot_r += q_ddot_r * dt
    q_r += q_dot_r * dt

    # Registrazione errori
    err_l_hist.append(el.copy())
    err_r_hist.append(er.copy())

    pe_l = compute_kinematics(q_l)[-1][0:3, 3]
    pe_r = compute_kinematics(q_r)[-1][0:3, 3]
    pe_ld = compute_kinematics(q_d_left[i])[-1][0:3, 3]
    pe_rd = compute_kinematics(q_d_right[i])[-1][0:3, 3]

    ep_l_hist.append(np.linalg.norm(pe_ld - pe_l))
    ep_r_hist.append(np.linalg.norm(pe_rd - pe_r))

    # Distanza tra le mani e violazione del vincolo nominale d0
    d_nominal = 0.40  # distanza fittizia nominale iniziale
    d_current = np.linalg.norm(pe_l - pe_r)
    delta_d_hist.append(abs(d_current - d_nominal))

err_l_hist = np.array(err_l_hist)
err_r_hist = np.array(err_r_hist)

print("\n=== VALORI DA INSERIRE NEL TESTO TASK 2 ===")
print(f"Max errore pos. mano sx: {np.max(ep_l_hist):.5f} m")
print(f"Max errore pos. mano dx: {np.max(ep_r_hist):.5f} m")
print(f"Max violazione vincolo Delta d: {np.max(delta_d_hist):.5f} m")

# --- 4. GENERAZIONE GRAFICI TASK 2 ---
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

for j in range(7):
    ax1.plot(time, err_l_hist[:, j], label=f'$q_{j + 1}$')
ax1.set_ylabel("Errore $e$ [rad]")
ax1.set_title("(a) Errori di giunto - Braccio Sinistro (Task 2)")
ax1.axvline(2.0, color='k', linestyle=':', alpha=0.6, label='Inizio Shaking')
ax1.legend(loc='upper right', ncol=7, fontsize=8)
ax1.grid(True, linestyle='--', alpha=0.6)

for j in range(7):
    ax2.plot(time, err_r_hist[:, j], label=f'$q_{j + 1}$')
ax2.set_ylabel("Errore $e$ [rad]")
ax2.set_xlabel("Tempo [s]")
ax2.set_title("(b) Errori di giunto - Braccio Destro (Task 2)")
ax2.axvline(2.0, color='k', linestyle=':', alpha=0.6)
ax2.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.savefig("controllo_task2.png", dpi=300, bbox_inches='tight')

# Grafico vincolo bimanuale
fig_v, ax_v = plt.subplots(figsize=(10, 4))
ax_v.plot(time, delta_d_hist, 'r-', linewidth=1.5)
ax_v.set_ylabel(r"$\Delta d(t)$ [m]")
ax_v.set_xlabel("Tempo [s]")
ax_v.set_title("Variazione della distanza tra le mani rispetto al valore nominale")
ax_v.axvline(2.0, color='k', linestyle=':', alpha=0.6)
ax_v.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.savefig("controllo_task2_vincolo.png", dpi=300, bbox_inches='tight')

plt.show()
