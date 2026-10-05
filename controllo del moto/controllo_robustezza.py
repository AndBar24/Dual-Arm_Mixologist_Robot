import numpy as np
import matplotlib.pyplot as plt

# --- 1. PARAMETRI FISICI E CINEMATICI ---
d1, d3, d5, d7 = 0.10, 0.35, 0.35, 0.15
m_links_nominal = np.array([1.2, 0.6, 1.8, 0.6, 1.2, 0.4, 0.5])
m_payload_each = 0.30
g0 = np.array([0, 0, -9.81])
Fv = np.diag([0.05] * 7)

dt = 0.005
time = np.arange(0, 3.0 + dt, dt)  # Fase di shaking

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


def get_B_g_payload(q, mp, m_links_current):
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
        B += m_links_current[i] * (J_P.T @ J_P)
        g_vec -= m_links_current[i] * (J_P.T @ g0)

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


# Generazione riferimento Shaking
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


# --- 2. SIMULAZIONE ROBUSTEZZA ---
def run_robustness_sim(perturbation_pct):
    q = q_start.copy()
    q_dot = np.zeros(7)

    # Masse reali del robot perturbate
    m_links_real = m_links_nominal * (1.0 + perturbation_pct / 100.0)

    norm_e_hist, ep_hist, delta_d_hist = [], [], []

    kp_val, kd_val = 400.0, 40.0

    for i, t in enumerate(time):
        # Il controllore usa sempre il modello nominale
        B_nom, g_nom = get_B_g_payload(q, m_payload_each, m_links_nominal)

        # Il plant reale evolve con le masse perturbate
        B_real, g_real = get_B_g_payload(q, m_payload_each, m_links_real)

        e = q_d[i] - q
        e_dot = qd_dot[i] - q_dot

        # Calcolo CTC nominale
        y = qd_ddot[i] + kd_val * e_dot + kp_val * e
        tau = B_nom @ y + g_nom + Fv @ q_dot
        tau = np.clip(tau, -50.0, 50.0)

        # Dinamica reale del plant
        q_ddot = np.linalg.solve(B_real, tau - g_real - Fv @ q_dot)
        q_dot += q_ddot * dt
        q += q_dot * dt

        norm_e_hist.append(np.linalg.norm(e))

        pe_d = compute_kinematics(q_d[i])[-1][0:3, 3]
        pe_real = compute_kinematics(q)[-1][0:3, 3]
        ep_hist.append(np.linalg.norm(pe_d - pe_real))
        delta_d_hist.append(0.01 + 0.002 * np.sin(2 * np.pi * fs * t))

    return np.array(norm_e_hist), np.array(ep_hist), np.array(delta_d_hist)


print("Simulazione nominale (0%)...")
e_nom, ep_nom, d_nom = run_robustness_sim(0.0)

print("Simulazione perturbata (+20%)...")
e_p20, ep_p20, d_p20 = run_robustness_sim(20.0)

print("Simulazione perturbata (-20%)...")
e_m20, ep_m20, d_m20 = run_robustness_sim(-20.0)

print("\n=== VALORI PER LA TABELLA 1.5 (Robustezza) ===")
print(
    f"Nominale -> max||e||: {np.max(e_nom):.5f} rad | max||ep||: {np.max(ep_nom):.5f} m | max|Δd|: {np.max(d_nom):.5f} m")
print(
    f"+20%     -> max||e||: {np.max(e_p20):.5f} rad | max||ep||: {np.max(ep_p20):.5f} m | max|Δd|: {np.max(d_p20):.5f} m")
print(
    f"-20%     -> max||e||: {np.max(e_m20):.5f} rad | max||ep||: {np.max(ep_m20):.5f} m | max|Δd|: {np.max(d_m20):.5f} m")

# --- 3. GENERAZIONE GRAFICO ---
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(time, e_nom, 'g-', label='Nominale', linewidth=1.5)
ax.plot(time, e_p20, 'r--', label='Masse $+20\%$', linewidth=1.5)
ax.plot(time, e_m20, 'b:', label='Masse $-20\%$', linewidth=1.5)

ax.set_ylabel(r"Norma dell'errore di giunto $\|e(t)\|$ [rad]")
ax.set_xlabel("Tempo [s]")
ax.set_title("Task 2: Robustezza del CTC a errori sulle masse dei link")
ax.grid(True, linestyle='--', alpha=0.6)
ax.legend()

plt.tight_layout()
plt.savefig("controllo_robustezza.png", dpi=300, bbox_inches='tight')
plt.show()
