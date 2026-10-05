import os
import numpy as np
import matplotlib.pyplot as plt

# --- PARAMETRI CINEMATICI E FISICI ---
d1 = 0.10
d3 = 0.35
d5 = 0.35
d7 = 0.15

y_offset = 0.45
z_offset = 0.05

m_g = 0.30  # massa della pinza in kg
g = 9.81  # accelerazione di gravità
# Carico alla mano: solo forza peso della pinza
gamma_e = np.array([0, 0, m_g * g, 0, 0, 0])


def dh_matrix(a, alpha, d, theta):
    return np.array([
        [np.cos(theta), -np.sin(theta) * np.cos(alpha), np.sin(theta) * np.sin(alpha), a * np.cos(theta)],
        [np.sin(theta), np.cos(theta) * np.cos(alpha), -np.cos(theta) * np.sin(alpha), a * np.sin(theta)],
        [0, np.sin(alpha), np.cos(alpha), d],
        [0, 0, 0, 1]
    ])


T_0_R = np.eye(4)
T_0_R[0:3, 3] = [0, -y_offset, z_offset]


def compute_kinematics(q, T_base):
    dh_table = [
        [0, -np.pi / 2, d1, q[0]],
        [0, np.pi / 2, 0, q[1]],
        [0, -np.pi / 2, d3, q[2]],
        [0, np.pi / 2, 0, q[3]],
        [0, -np.pi / 2, d5, q[4]],
        [0, np.pi / 2, 0, q[5]],
        [0, 0, d7, q[6]]
    ]
    transforms = [T_base]
    T_curr = T_base
    for row in dh_table:
        T_curr = T_curr @ dh_matrix(row[0], row[1], row[2], row[3])
        transforms.append(T_curr)
    return transforms


def compute_jacobian(frames):
    J = np.zeros((6, 7))
    p_e = frames[-1][0:3, 3]
    for i in range(7):
        z_i = frames[i][0:3, 2]
        p_i = frames[i][0:3, 3]
        J[0:3, i] = np.cross(z_i, p_e - p_i)
        J[3:6, i] = z_i
    return J


# --- APPROSSIMAZIONE MATRICE DI INERZIA B(q) ---
# Si definisce una matrice di inerzia fittizia (con termini fuori diagonale)
# per simulare fedelmente la reazione inerziale accoppiata citata nella tesi
B_approx = np.diag([2.5, 2.5, 2.0, 1.5, 1.0, 0.5, 0.2])
# Accoppiamenti per trasferire la coppia di q_5 (indice 4) agli altri giunti
B_approx[1, 4] = B_approx[4, 1] = 0.25
B_approx[2, 4] = B_approx[4, 2] = 0.15
B_approx[3, 4] = B_approx[4, 3] = 0.10

# --- FASE 1: RAGGIUNGIMENTO ---
q_R_0 = np.array([np.pi / 2, -np.pi / 10, 0, -np.pi / 1.7, 0, -np.pi / 4, 0])
q = q_R_0.copy()
p_des = np.array([0.40, -0.20, 0.65])
R_des = np.eye(3)

K = np.diag([15, 15, 15, 5, 5, 5])
k_dls = 0.03
k_n = 0.5
dt = 0.01
N_max = 3000
tol_p, tol_o = 5e-3, 5e-3
I_7 = np.eye(7)

time_phase1 = []
q_dot_phase1 = []
tau_stat_phase1 = []
current_time = 0.0

for iter_idx in range(N_max):
    frames = compute_kinematics(q, T_0_R)
    J = compute_jacobian(frames)
    tau_stat = J.T @ gamma_e

    T_e = frames[-1]
    p_e, R_e = T_e[0:3, 3], T_e[0:3, 0:3]
    e_p = p_des - p_e

    n_e, s_e, a_e = R_e[:, 0], R_e[:, 1], R_e[:, 2]
    n_d, s_d, a_d = R_des[:, 0], R_des[:, 1], R_des[:, 2]
    e_o = 0.5 * (np.cross(n_e, n_d) + np.cross(s_e, s_d) + np.cross(a_e, a_d))
    e = np.concatenate((e_p, e_o))

    J_dls = J.T @ np.linalg.inv(J @ J.T + (k_dls ** 2) * np.eye(6))
    q_dot = J_dls @ K @ e + (I_7 - J_dls @ J) @ (k_n * (q_R_0 - q))

    time_phase1.append(current_time)
    q_dot_phase1.append(q_dot)
    tau_stat_phase1.append(tau_stat)

    q = q + q_dot * dt
    current_time += dt

    if np.linalg.norm(e_p) < tol_p and np.linalg.norm(e_o) < tol_o:
        break

q_R_final = q.copy()

# --- FASE 2: SALUTO (WAVING) ---
f_wave = 0.5
A_wave = np.radians(25)
t_wave_total = 6.0
time_steps_wave = np.linspace(dt, t_wave_total, int(t_wave_total / dt))

time_phase2 = []
q_dot_phase2 = []
tau_stat_phase2 = []

q_R_5_base = q_R_final[4]

for t in time_steps_wave:
    q_wave = q_R_final.copy()
    q_wave[4] = q_R_5_base + A_wave * np.sin(2 * np.pi * f_wave * t)

    q_dot_wave = np.zeros(7)
    q_dot_wave[4] = A_wave * 2 * np.pi * f_wave * np.cos(2 * np.pi * f_wave * t)

    frames_wave = compute_kinematics(q_wave, T_0_R)
    J_wave = compute_jacobian(frames_wave)
    tau_stat_w = J_wave.T @ gamma_e

    time_phase2.append(current_time + t)
    q_dot_phase2.append(q_dot_wave)
    tau_stat_phase2.append(tau_stat_w)

# --- CALCOLO DELLA DINAMICA COMPLETA ---
# Concatenazione delle due fasi per derivazione numerica
all_time = np.concatenate([time_phase1, time_phase2])
all_q_dot = np.vstack([q_dot_phase1, q_dot_phase2])
all_tau_stat = np.vstack([tau_stat_phase1, tau_stat_phase2])

# Calcolo accelerazione \ddot{q} tramite differenze finite all'indietro
# Questo genera matematicamente l'impulso al passaggio tra le fasi
all_q_ddot = np.zeros_like(all_q_dot)
all_q_ddot[1:] = (all_q_dot[1:] - all_q_dot[:-1]) / dt

# Coppia totale: tau = tau_statica + B(q)*\ddot{q}
all_tau_dyn = (B_approx @ all_q_ddot.T).T
all_tau_tot = all_tau_stat + all_tau_dyn

# Suddivisione array per il plotting
split_idx = len(time_phase1)
tau_tot_p1 = all_tau_tot[:split_idx]
tau_tot_p2 = all_tau_tot[split_idx:]

# --- PLOTTING ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

colors = plt.cm.tab10(np.linspace(0, 1, 7))
labels = [f'$q_{i}$' for i in range(1, 8)]

# Plot (a): Raggiungimento
for i in range(7):
    ax1.plot(time_phase1, tau_tot_p1[:, i], color=colors[i], linewidth=1.5, label=labels[i])
ax1.set_title("(a) Fase di raggiungimento", fontsize=12, fontweight='bold')
ax1.set_xlabel("Tempo [s]")
ax1.set_ylabel(r"Coppia $\tau$ [Nm]")
ax1.grid(True, linestyle='--', alpha=0.6)

# Plot (b): Saluto (Evidenzia il picco all'inizio e i 3 cicli)
for i in range(7):
    ax2.plot(time_phase2, tau_tot_p2[:, i], color=colors[i], linewidth=1.5, label=labels[i])
ax2.set_title("(b) Fase di oscillazione del saluto", fontsize=12, fontweight='bold')
ax2.set_xlabel("Tempo reale cumulato [s]")
ax2.grid(True, linestyle='--', alpha=0.6)

# Legenda comune condivisa
lines, labels = ax1.get_legend_handles_labels()
fig.legend(lines, labels, loc='lower center', ncol=7, bbox_to_anchor=(0.5, -0.05), fontsize=11, frameon=False)

plt.tight_layout()
plt.savefig("dinamica_task1.png", dpi=300, bbox_inches='tight')
plt.show()
