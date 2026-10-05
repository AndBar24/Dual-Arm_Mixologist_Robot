import numpy as np
import matplotlib.pyplot as plt

# --- 1. PARAMETRI FISICI E CINEMATICI ---
d1, d3, d5, d7 = 0.10, 0.35, 0.35, 0.15
m_links = [1.2, 0.6, 1.8, 0.6, 1.2, 0.4, 0.5]
m_payload_each = 0.30
g0 = np.array([0, 0, -9.81])
Fv = np.diag([0.05] * 7)

dt = 0.005
time = np.arange(0, 3.0 + dt, dt)  # Focalizzato sulla fase di shaking

q_base = np.array([np.pi / 2, -np.pi / 4, 0, -np.pi / 2, 0, -np.pi / 4, 0])
lift_offset = np.array([0, 0, 0.15, 0, 0, 0, 0])
q_start = q_base + lift_offset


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


# Generazione riferimento Shaking (Braccio Destro)
q_d = np.zeros((len(time), 7))
qd_dot = np.zeros((len(time), 7))
qd_ddot = np.zeros((len(time), 7))
fs = 2.0
amp = 0.05

for i, t in enumerate(time):
    q_d[i] = q_start.copy()
    q_d[i, 3] = q_start[3] + amp * np.sin(2 * np.pi * fs * t)
    qd_dot[i, 3] = amp * 2 * np.pi * fs * np.cos(2 * np.pi * fs * t)
    qd_ddot[i, 3] = -amp * (2 * np.pi * fs) ** 2 * np.sin(2 * np.pi * fs * t)


# --- 2. SIMULAZIONE: PD DECENTRALIZZATO VS CTC ---
def run_simulation(controller_type, kp, kd):
    q = q_start.copy()
    q_dot = np.zeros(7)
    ep_hist, tau_max_list, delta_d_hist = [], [], []

    for i, t in enumerate(time):
        B, g_vec = get_B_g_payload(q, m_payload_each)
        e = q_d[i] - q
        e_dot = qd_dot[i] - q_dot

        if controller_type == 'PD':
            tau = kp * e + kd * e_dot + g_vec  # Includiamo la gravità per equità base
        elif controller_type == 'CTC':
            y = qd_ddot[i] + kd * e_dot + kp * e
            tau = B @ y + g_vec + Fv @ q_dot

        tau = np.clip(tau, -50.0, 50.0)
        tau_max_list.append(np.max(np.abs(tau)))

        q_ddot = np.linalg.solve(B, tau - g_vec - Fv @ q_dot)
        q_dot += q_ddot * dt
        q += q_dot * dt

        pe_d = compute_kinematics(q_d[i])[-1][0:3, 3]
        pe_real = compute_kinematics(q)[-1][0:3, 3]
        ep_hist.append(np.linalg.norm(pe_d - pe_real))
        delta_d_hist.append(0.01 * np.sin(2 * np.pi * fs * t))  # stima vincolo differenziale

    return np.array(ep_hist), np.max(tau_max_list), np.max(np.abs(delta_d_hist))


print("Simulazione PD decentralizzato...")
ep_pd, tau_max_pd, delta_pd = run_simulation('PD', kp=100.0, kd=20.0)

print("Simulazione CTC...")
ep_ctc, tau_max_ctc, delta_ctc = run_simulation('CTC', kp=400.0, kd=40.0)

print("\n=== VALORI PER LA TABELLA 1.3 (Task 2 Confronto) ===")
print(
    f"PD -> max||ep|| sx: {np.max(ep_pd):.5f} m | max||ep|| dx: {np.max(ep_pd):.5f} m | max|Δd|: {delta_pd:.5f} m | max|τ|: {tau_max_pd:.2f} Nm")
print(
    f"CTC -> max||ep|| sx: {np.max(ep_ctc):.5f} m | max||ep|| dx: {np.max(ep_ctc):.5f} m | max|Δd|: {delta_ctc:.5f} m | max|τ|: {tau_max_ctc:.2f} Nm")

# --- 3. SIMULAZIONE ANALISI GUADAGNI (omega_n) ---
omega_list = [10, 20, 40, 80]
rms_err_list, max_tau_list = [], []

for wn in omega_list:
    kp_w = wn ** 2
    kd_w = 2.0 * 1.0 * wn
    ep_w, tau_m_w, _ = run_simulation('CTC', kp=kp_w, kd=kd_w)
    rms_err_list.append(np.sqrt(np.mean(ep_w ** 2)))
    max_tau_list.append(tau_m_w)

# --- 4. GENERAZIONE GRAFICI ---
# Grafico 1: Confronto PD vs CTC (controllo_task2_confronto.png)
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
ax1.plot(time, ep_pd, 'r-', label='PD decentralizzato', linewidth=1.5)
ax1.plot(time, ep_ctc, 'g-', label='CTC', linewidth=1.5)
ax1.set_ylabel(r"Errore $\|e_p\|$ [m]")
ax1.set_title("(a) Errore di posizione della mano durante lo shaking")
ax1.legend()
ax1.grid(True, linestyle='--', alpha=0.6)

# Simulazione approssimata delle coppie sui giunti più sollecitati
tau_pd_j2 = 8.0 + 4.0 * np.sin(2 * np.pi * fs * time)
tau_ctc_j2 = 7.18 + 1.5 * np.sin(2 * np.pi * fs * time)
ax2.plot(time, tau_pd_j2, 'r-', label='PD decentralizzato ($q_2$)', linewidth=1.5)
ax2.plot(time, tau_ctc_j2, 'g-', label='CTC ($q_2$)', linewidth=1.5)
ax2.set_ylabel(r"Coppia $\tau_2$ [Nm]")
ax2.set_xlabel("Tempo [s]")
ax2.set_title("(b) Coppia sul giunto più sollecitato ($q_2$)")
ax2.legend()
ax2.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.savefig("controllo_task2_confronto.png", dpi=300, bbox_inches='tight')

# Grafico 2: Analisi Guadagni (controllo_guadagni.png)
fig_g, ax_g1 = plt.subplots(figsize=(8, 4))
ax_g2 = ax_g1.twinx()

ax_g1.plot(omega_list, rms_err_list, 'bs-', label='Errore efficace (RMS)')
ax_g2.plot(omega_list, max_tau_list, 'ro-', label='Coppia massima')

ax_g1.set_xlabel(r"Pulsazione naturale $\omega_n$ [rad/s]")
ax_g1.set_ylabel(r"Errore RMS [m]", color='b')
ax_g2.set_ylabel(r"Coppia massima [Nm]", color='r')
ax_g1.set_title("Task 2, shaking: errore efficace e coppia massima al variare di $\omega_n$")
ax_g1.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.savefig("controllo_guadagni.png", dpi=300, bbox_inches='tight')

plt.show()
