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

# Se True la pinza (m_g) è trattata come massa puntiforme in p_e anche nel
# termine inerziale: B_tot = B_bracci + m_g * J_P^T J_P (eq. 7.13 della tesi).
# Mettere False se la pinza è già compresa nei 0.5 kg del link 7 ("mano e pinza").
INCLUDE_GRIPPER_INERTIA = True

# --- PARAMETRI DINAMICI DEI LINK (Tabella 7.1 della tesi) ---
# tipo: 'cyl' = cilindro omogeneo (asse lungo z_{i-1}), 'sph' = modulo sferico
r_m = 0.04
link_params = [
    # tipo,  massa [kg], lunghezza d_i [m], raggio [m]
    ('cyl', 1.2, d1, 0.04),  # link 1: supporto spalla
    ('sph', 0.6, 0.0, r_m),  # link 2: modulo sferico spalla
    ('cyl', 1.8, d3, 0.04),  # link 3: braccio
    ('sph', 0.6, 0.0, r_m),  # link 4: modulo sferico gomito
    ('cyl', 1.2, d5, 0.04),  # link 5: avambraccio
    ('sph', 0.4, 0.0, r_m),  # link 6: modulo sferico polso
    ('cyl', 0.5, d7, 0.03),  # link 7: mano e pinza
]


def link_inertia_tensor(kind, m, d, r):
    """Tensore d'inerzia nel baricentro, in una terna con z lungo l'asse del link."""
    if kind == 'cyl':
        I_ax = 0.5 * m * r ** 2  # momento assiale
        I_tr = m / 12.0 * (3 * r ** 2 + d ** 2)  # momento trasversale
        return np.diag([I_tr, I_tr, I_ax])
    return (2.0 / 5.0) * m * r ** 2 * np.eye(3)  # sfera: inerzia isotropa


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


# --- MATRICE DI INERZIA REALE B(q) (eq. 7.7 della tesi) ---
def compute_inertia_matrix(frames, J=None):
    """
    B(q) = sum_i  m_i J_P^(li)T J_P^(li) + J_O^(li)T R_i I_i R_i^T J_O^(li)

    Il link i va dall'origine O_{i-1} a O_i (a_i = 0) con asse lungo z_{i-1};
    il baricentro è a metà segmento. Il link i è mosso solo dai giunti 1..i.
    """
    B = np.zeros((7, 7))
    for i in range(1, 8):  # link i = 1..7
        kind, m, d, r = link_params[i - 1]
        p_a = frames[i - 1][0:3, 3]
        p_b = frames[i][0:3, 3]
        p_li = 0.5 * (p_a + p_b)  # baricentro
        R_i = frames[i - 1][0:3, 0:3]  # terna con z lungo l'asse del link
        I_i = link_inertia_tensor(kind, m, d, r)

        J_P = np.zeros((3, 7))
        J_O = np.zeros((3, 7))
        for j in range(i):  # giunti 1..i (indici 0..i-1)
            z_j = frames[j][0:3, 2]
            p_j = frames[j][0:3, 3]
            J_P[:, j] = np.cross(z_j, p_li - p_j)
            J_O[:, j] = z_j

        B += m * J_P.T @ J_P + J_O.T @ (R_i @ I_i @ R_i.T) @ J_O

    if INCLUDE_GRIPPER_INERTIA:
        if J is None:
            J = compute_jacobian(frames)
        J_P_e = J[0:3, :]
        B += m_g * J_P_e.T @ J_P_e
    return B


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
q_phase1 = []
q_dot_phase1 = []
tau_stat_phase1 = []
B_phase1 = []
current_time = 0.0

for iter_idx in range(N_max):
    frames = compute_kinematics(q, T_0_R)
    J = compute_jacobian(frames)
    tau_stat = J.T @ gamma_e
    B_q = compute_inertia_matrix(frames, J)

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
    q_phase1.append(q.copy())
    q_dot_phase1.append(q_dot)
    tau_stat_phase1.append(tau_stat)
    B_phase1.append(B_q)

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
q_phase2 = []
q_dot_phase2 = []
tau_stat_phase2 = []
B_phase2 = []

q_R_5_base = q_R_final[4]

for t in time_steps_wave:
    q_wave = q_R_final.copy()
    q_wave[4] = q_R_5_base + A_wave * np.sin(2 * np.pi * f_wave * t)

    q_dot_wave = np.zeros(7)
    q_dot_wave[4] = A_wave * 2 * np.pi * f_wave * np.cos(2 * np.pi * f_wave * t)

    frames_wave = compute_kinematics(q_wave, T_0_R)
    J_wave = compute_jacobian(frames_wave)
    tau_stat_w = J_wave.T @ gamma_e
    B_w = compute_inertia_matrix(frames_wave, J_wave)

    time_phase2.append(current_time + t)
    q_phase2.append(q_wave)
    q_dot_phase2.append(q_dot_wave)
    tau_stat_phase2.append(tau_stat_w)
    B_phase2.append(B_w)

# --- CALCOLO DELLA DINAMICA ---
all_time = np.concatenate([time_phase1, time_phase2])
all_q_dot = np.vstack([q_dot_phase1, q_dot_phase2])
all_tau_stat = np.vstack([tau_stat_phase1, tau_stat_phase2])
all_B = np.concatenate([B_phase1, B_phase2], axis=0)  # (N, 7, 7)

# Verifica: B(q) deve essere simmetrica e definita positiva
sym_err = max(np.linalg.norm(Bk - Bk.T) for Bk in all_B)
min_eig = min(np.linalg.eigvalsh(0.5 * (Bk + Bk.T)).min() for Bk in all_B)
print(f"max ||B - B^T||  = {sym_err:.2e}")
print(f"min autovalore B = {min_eig:.4e}  (deve essere > 0)")

# Accelerazione \ddot{q} tramite differenze finite all'indietro
# (genera l'impulso al passaggio tra le fasi)
all_q_ddot = np.zeros_like(all_q_dot)
all_q_ddot[1:] = (all_q_dot[1:] - all_q_dot[:-1]) / dt

# Termine inerziale con B(q(t)) calcolata a ogni istante: B(q_k) * \ddot{q}_k
all_tau_dyn = np.einsum('kij,kj->ki', all_B, all_q_ddot)
all_tau_tot = all_tau_stat + all_tau_dyn

# Suddivisione array per il plotting
split_idx = len(time_phase1)
tau_tot_p1 = all_tau_tot[:split_idx]
tau_tot_p2 = all_tau_tot[split_idx:]

# --- PLOTTING ---
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 10))

colors = plt.cm.tab10(np.linspace(0, 1, 7))
labels = [f'$q_{i}$' for i in range(1, 8)]

# Plot (a): Raggiungimento
for i in range(7):
    ax1.plot(time_phase1, tau_tot_p1[:, i], color=colors[i], linewidth=1.5, label=labels[i])
ax1.set_title("(a) Fase di raggiungimento", fontsize=12, fontweight='bold')
ax1.set_xlabel("Tempo [s]")
ax1.set_ylabel(r"Coppia $\tau$ [Nm]")
ax1.grid(True, linestyle='--', alpha=0.6)

# Plot (b): Saluto
for i in range(7):
    ax2.plot(time_phase2, tau_tot_p2[:, i], color=colors[i], linewidth=1.5, label=labels[i])
ax2.set_title("(b) Fase di oscillazione del saluto", fontsize=12, fontweight='bold')
ax2.set_xlabel("Tempo reale cumulato [s]")
ax2.grid(True, linestyle='--', alpha=0.6)

# Legenda comune condivisa
lines, labels = ax1.get_legend_handles_labels()
fig.legend(lines, labels, loc='lower center', ncol=7, bbox_to_anchor=(0.5, -0.02), fontsize=11, frameon=False)

plt.tight_layout()
plt.savefig("dinamica_task1.png", dpi=300, bbox_inches='tight')
plt.show()
