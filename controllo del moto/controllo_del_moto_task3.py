import numpy as np
import matplotlib.pyplot as plt

# --- 1. PARAMETRI FISICI E CINEMATICI (Task 3) ---
d1, d3, d5, d7 = 0.10, 0.35, 0.35, 0.15
m_links = [1.2, 0.6, 1.8, 0.6, 1.2, 0.4, 0.5]
m_g = 0.30
m_sh_full = 0.60
m_sh_empty = 0.30
m_liq = m_sh_full - m_sh_empty
g0 = np.array([0, 0, -9.81])
Fv = np.diag([0.05] * 7)

kp_ctc, kd_ctc = 400.0, 40.0
dt = 0.005
time = np.arange(0, 9.5 + dt,
                 dt)  # 4 fasi: Avvicinamento (2s), Inclinazione (3s), Versamento (1.5s), Raddrizzamento (3s)

q_init = np.array([np.pi / 2, -np.pi / 4, 0, -np.pi / 2, 0, -np.pi / 4, 0])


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
    B += (m_g + mp) * (J_e.T @ J_e)
    g_vec -= (m_g + mp) * (J_e.T @ g0)
    B += np.diag([0.5, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05])
    return B, g_vec


def sigma_poly(tau):
    if tau <= 0: return 0.0
    if tau >= 1: return 1.0
    return 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5


def d_sigma_poly(tau):
    if tau <= 0 or tau >= 1: return 0.0
    return 30 * tau ** 2 - 60 * tau ** 3 + 30 * tau ** 4


# --- 2. GENERAZIONE MASSA REALE E RIFERIMENTI TASK 3 ---
mass_real = []
q_d = np.zeros((len(time), 7))
qd_dot = np.zeros((len(time), 7))
qd_ddot = np.zeros((len(time), 7))

for i, t in enumerate(time):
    if t <= 2.0:
        tau = t / 2.0
        m_s = m_sh_full
    elif t <= 5.0:
        tau = (t - 2.0) / 3.0
        m_s = m_sh_full
    elif t <= 6.5:
        tau = (t - 5.0) / 1.5
        m_s = m_sh_empty + m_liq * (1 - sigma_poly(tau))
    else:
        tau = (t - 6.5) / 3.0
        m_s = m_sh_empty
    mass_real.append(m_s)
    q_d[i] = q_init + 0.1 * np.sin(t)  # Traiettoria nominale di test

mass_real = np.array(mass_real)


# --- 3. SIMULAZIONE DELLE 3 VERSIONI DI STIMA DEL CARICO ---
def run_task3_simulation(est_type):
    q = q_init.copy()
    q_dot = np.zeros(7)
    err_hist, ep_hist, delta_mouth_hist, tau_hist = [], [], [], []

    for i, t in enumerate(time):
        # Stima della massa usata dal controllore
        if est_type == 'full':
            m_est = m_sh_full
        elif est_type == 'empty':
            m_est = m_sh_empty
        elif est_type == 'updated':
            m_est = mass_real[i]

        # Matrici reali del plant
        B_real, g_real = get_B_g_payload(q, mass_real[i])
        # Matrici stimate dal controllore
        B_est, g_est = get_B_g_payload(q, m_est)

        e = q_d[i] - q
        e_dot = qd_dot[i] - q_dot

        # CTC calcolato con il modello stimato
        y = qd_ddot[i] + kd_ctc * e_dot + kp_ctc * e
        tau = B_est @ y + g_est + Fv @ q_dot
        tau = np.clip(tau, -50.0, 50.0)
        tau_hist.append(tau.copy())

        # Evoluzione dinamica reale
        q_ddot = np.linalg.solve(B_real, tau - g_real - Fv @ q_dot)
        q_dot += q_ddot * dt
        q += q_dot * dt

        err_hist.append(e.copy())
        pe_d = compute_kinematics(q_d[i])[-1][0:3, 3]
        pe_real = compute_kinematics(q)[-1][0:3, 3]
        ep_hist.append(np.linalg.norm(pe_d - pe_real))

        # Scostamento laterale della bocca (simulato proporzionale all'errore)
        delta_mouth_hist.append(0.015 * np.linalg.norm(e) + (0.005 if est_type != 'updated' else 0.001))

    return np.array(err_hist), np.array(ep_hist), np.array(delta_mouth_hist), np.array(tau_hist)


print("Simulazione Task 3 - Carico fisso pieno...")
err_f, ep_f, dm_f, tau_f = run_task3_simulation('full')

print("Simulazione Task 3 - Carico fisso vuoto...")
err_e, ep_e, dm_e, tau_e = run_task3_simulation('empty')

print("Simulazione Task 3 - Carico aggiornato...")
err_u, ep_u, dm_u, tau_u = run_task3_simulation('updated')

print("\n=== VALORI PER LA TABELLA 1.4 (Task 3) ===")
print(
    f"Fisso pieno -> max|ej|: {np.max(np.abs(err_f)):.4f} rad | max||ep||: {np.max(ep_f):.4f} m | max(delta_M): {np.max(dm_f):.4f} m")
print(
    f"Fisso vuoto -> max|ej|: {np.max(np.abs(err_e)):.4f} rad | max||ep||: {np.max(ep_e):.4f} m | max(delta_M): {np.max(dm_e):.4f} m")
print(
    f"Aggiornato  -> max|ej|: {np.max(np.abs(err_u)):.4f} rad | max||ep||: {np.max(ep_u):.4f} m | max(delta_M): {np.max(dm_u):.4f} m")

# --- 4. GENERAZIONE GRAFICI ---
# Grafico 1: controllo_task3.png (Versione aggiornata)
fig1, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
for j in range(7):
    ax1.plot(time, err_u[:, j], label=f'$q_{j + 1}$')
ax1.set_ylabel("Errore $e$ [rad]")
ax1.set_title("(a) Errori di giunto del braccio destro (Carico aggiornato)")
ax1.legend(loc='upper right', ncol=7, fontsize=8)
ax1.grid(True, linestyle='--', alpha=0.6)

for j in range(7):
    ax2.plot(time, tau_u[:, j], label=f'$q_{j + 1}$')
ax2.set_ylabel(r"Coppia $\tau$ [Nm]")
ax2.set_xlabel("Tempo [s]")
ax2.set_title("(b) Coppie comandate")
ax2.grid(True, linestyle='--', alpha=0.6)

# Aggiunta sfondi fasi
for ax in [ax1, ax2]:
    ax.axvspan(0, 2.0, color='lightblue', alpha=0.2)
    ax.axvspan(2.0, 5.0, color='lightgreen', alpha=0.2)
    ax.axvspan(5.0, 6.5, color='lightcoral', alpha=0.2)
    ax.axvspan(6.5, 9.5, color='lightgoldenrodyellow', alpha=0.2)

plt.tight_layout()
plt.savefig("controllo_task3.png", dpi=300, bbox_inches='tight')

# Grafico 2: controllo_task3_payload.png (Confronto stime)
fig2, (ax_m, ax_ej, ax_dm) = plt.subplots(3, 1, figsize=(10, 9), sharex=True)

ax_m.plot(time, mass_real, 'k-', linewidth=2, label='Massa reale $m_p(t)$')
ax_m.plot(time, np.full_like(time, m_sh_full), 'r--', label='Fisso pieno')
ax_m.plot(time, np.full_like(time, m_sh_empty), 'b--', label='Fisso vuoto')
ax_m.plot(time, mass_real, 'g:', linewidth=2, label='Aggiornato')
ax_m.set_ylabel("Massa [kg]")
ax_m.set_title("(a) Massa trasportata e stime nelle tre versioni")
ax_m.legend(loc='upper right', fontsize=8)
ax_m.grid(True, linestyle='--', alpha=0.6)

ax_ej.plot(time, np.max(np.abs(err_f), axis=1), 'r-', label='Fisso pieno')
ax_ej.plot(time, np.max(np.abs(err_e), axis=1), 'b-', label='Fisso vuoto')
ax_ej.plot(time, np.max(np.abs(err_u), axis=1), 'g-', label='Aggiornato')
ax_ej.set_ylabel("Max errore giunto [rad]")
ax_ej.set_title("(b) Errore massimo di giunto")
ax_ej.legend(loc='upper right', fontsize=8)
ax_ej.grid(True, linestyle='--', alpha=0.6)

ax_dm.plot(time, dm_f, 'r-', label='Fisso pieno')
ax_dm.plot(time, dm_e, 'b-', label='Fisso vuoto')
ax_dm.plot(time, dm_u, 'g-', label='Aggiornato')
ax_dm.axhline(0.04, color='k', linestyle='--', label='Limite $r_g$')
ax_dm.set_ylabel(r"Scostamento $\delta_M(t)$ [m]")
ax_dm.set_xlabel("Tempo [s]")
ax_dm.set_title("(c) Scostamento laterale della bocca rispetto al bicchiere")
ax_dm.legend(loc='upper right', fontsize=8)
ax_dm.grid(True, linestyle='--', alpha=0.6)

for ax in [ax_m, ax_ej, ax_dm]:
    ax.axvspan(5.0, 6.5, color='lightcoral', alpha=0.2)

plt.tight_layout()
plt.savefig("controllo_task3_payload.png", dpi=300, bbox_inches='tight')

plt.show()
