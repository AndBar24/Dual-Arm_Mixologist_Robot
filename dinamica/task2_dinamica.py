import numpy as np
import matplotlib.pyplot as plt

# --- PARAMETRI CINEMATICI E FISICI ---
d1, d3, d5, d7 = 0.10, 0.35, 0.35, 0.15
y_offset, z_offset = 0.45, 0.05
g = 9.81

# Carico per braccio: pinza (0.3 kg) + metà shaker (0.3 kg) = 0.6 kg
m_g = 0.30
m_p = 0.30
m_tot = m_g + m_p
gamma_e = np.array([0, 0, m_tot * g, 0, 0, 0])

# --- PARAMETRI DINAMICI DEI LINK (Tabella 7.1 della tesi) ---
r_m = 0.04
link_params = [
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
        I_ax = 0.5 * m * r ** 2
        I_tr = m / 12.0 * (3 * r ** 2 + d ** 2)
        return np.diag([I_tr, I_tr, I_ax])
    return (2.0 / 5.0) * m * r ** 2 * np.eye(3)


def dh_matrix(a, alpha, d, theta):
    return np.array([
        [np.cos(theta), -np.sin(theta) * np.cos(alpha), np.sin(theta) * np.sin(alpha), a * np.cos(theta)],
        [np.sin(theta), np.cos(theta) * np.cos(alpha), -np.cos(theta) * np.sin(alpha), a * np.sin(theta)],
        [0, np.sin(alpha), np.cos(alpha), d],
        [0, 0, 0, 1]
    ])


T_0_R = np.eye(4)
T_0_R[0:3, 3] = [0, -y_offset, z_offset]
T_0_L = np.eye(4)
T_0_L[0:3, 3] = [0, y_offset, z_offset]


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
        z_i, p_i = frames[i][0:3, 2], frames[i][0:3, 3]
        J[0:3, i] = np.cross(z_i, p_e - p_i)
        J[3:6, i] = z_i
    return J


def compute_inertia_matrix(frames, J, m_load):
    """B(q) = sum_i [ m_i J_P^(li)T J_P^(li) + J_O^(li)T R_i I_i R_i^T J_O^(li) ] + m_load J_P^T J_P"""
    B = np.zeros((7, 7))
    for i in range(1, 8):
        kind, m, d, r = link_params[i - 1]
        p_a = frames[i - 1][0:3, 3]
        p_b = frames[i][0:3, 3]
        p_li = 0.5 * (p_a + p_b)
        R_i = frames[i - 1][0:3, 0:3]
        I_i = link_inertia_tensor(kind, m, d, r)

        J_P = np.zeros((3, 7))
        J_O = np.zeros((3, 7))
        for j in range(i):
            z_j = frames[j][0:3, 2]
            p_j = frames[j][0:3, 3]
            J_P[:, j] = np.cross(z_j, p_li - p_j)
            J_O[:, j] = z_j

        B += m * J_P.T @ J_P + J_O.T @ (R_i @ I_i @ R_i.T) @ J_O

    J_P_e = J[0:3, :]
    B += m_load * J_P_e.T @ J_P_e
    return B


# --- POSE DI RIPOSO (riferimento spazio nullo, coerente con tutti i task) ---
q_L_0 = np.array([-np.pi / 2, -np.pi / 10, 0, -np.pi / 1.7, 0, -np.pi / 4, 0])
q_R_0 = np.array([np.pi / 2, -np.pi / 10, 0, -np.pi / 1.7, 0, -np.pi / 4, 0])

# --- POSE INIZIALI DI PRESA (estratte da task2.py in radianti) ---
q_R = np.array([-1.788514, -2.764087, -2.364146, -1.840586, -2.114695, -1.180515, -2.567280])
q_L = np.array([-2.853392, -2.015836, -1.440604, -1.835677, -2.448715, -0.005811,  2.912047])

# Parametri traiettoria (coerenti con task2.py e Cap. 4)
dt = 0.01
t_total = 3.0
time_steps = np.arange(0, t_total, dt)
z_lift = 0.55
A_s = 0.10
f_s = 2.0

tau_L_stat_hist, tau_R_stat_hist = [], []
q_dot_L_hist, q_dot_R_hist = [], []
B_L_hist, B_R_hist = [], []

I_7 = np.eye(7)
k_dls = 0.03
k_n = 0.5

# --- SIMULAZIONE CINEMATICA E STATICA ---
for t in time_steps:
    v_cart = np.zeros(6)

    if t <= 1.0:  # Sollevamento (Quintico)
        tau_n = t / 1.0
        d_sigma = 30 * tau_n ** 2 - 60 * tau_n ** 3 + 30 * tau_n ** 4
        v_cart[2] = z_lift * d_sigma
    else:  # Shaking (Sinusoidale su asse x-z inclinato a 45 gradi)
        t_s = t - 1.0
        v_shake = A_s * 2 * np.pi * f_s * np.cos(2 * np.pi * f_s * t_s)
        v_cart[0] = v_shake * np.cos(np.pi / 4)
        v_cart[2] = v_shake * np.sin(np.pi / 4)

    # Braccio Sinistro
    frames_L = compute_kinematics(q_L, T_0_L)
    J_L = compute_jacobian(frames_L)
    tau_L_stat_hist.append(J_L.T @ gamma_e)
    B_L_hist.append(compute_inertia_matrix(frames_L, J_L, m_tot))

    J_dls_L = J_L.T @ np.linalg.inv(J_L @ J_L.T + (k_dls ** 2) * np.eye(6))
    q_dot_L = J_dls_L @ v_cart + (I_7 - J_dls_L @ J_L) @ (k_n * (q_L_0 - q_L))
    q_L += q_dot_L * dt
    q_dot_L_hist.append(q_dot_L)

    # Braccio Destro
    frames_R = compute_kinematics(q_R, T_0_R)
    J_R = compute_jacobian(frames_R)
    tau_R_stat_hist.append(J_R.T @ gamma_e)
    B_R_hist.append(compute_inertia_matrix(frames_R, J_R, m_tot))

    J_dls_R = J_R.T @ np.linalg.inv(J_R @ J_R.T + (k_dls ** 2) * np.eye(6))
    q_dot_R = J_dls_R @ v_cart + (I_7 - J_dls_R @ J_R) @ (k_n * (q_R_0 - q_R))
    q_R += q_dot_R * dt
    q_dot_R_hist.append(q_dot_R)

# --- DINAMICA ---
q_dot_L_hist = np.array(q_dot_L_hist)
q_dot_R_hist = np.array(q_dot_R_hist)
B_L_hist = np.array(B_L_hist)
B_R_hist = np.array(B_R_hist)

for nome, Bh in (("L", B_L_hist), ("R", B_R_hist)):
    sym_err = max(np.linalg.norm(Bk - Bk.T) for Bk in Bh)
    min_eig = min(np.linalg.eigvalsh(0.5 * (Bk + Bk.T)).min() for Bk in Bh)
    print(f"Braccio {nome}: max ||B - B^T|| = {sym_err:.2e}, min autovalore B = {min_eig:.4e}")

q_ddot_L = np.zeros_like(q_dot_L_hist)
q_ddot_R = np.zeros_like(q_dot_R_hist)
q_ddot_L[1:] = (q_dot_L_hist[1:] - q_dot_L_hist[:-1]) / dt
q_ddot_R[1:] = (q_dot_R_hist[1:] - q_dot_R_hist[:-1]) / dt

tau_L_dyn = np.einsum('kij,kj->ki', B_L_hist, q_ddot_L)
tau_R_dyn = np.einsum('kij,kj->ki', B_R_hist, q_ddot_R)

tau_L_tot = np.array(tau_L_stat_hist) + tau_L_dyn
tau_R_tot = np.array(tau_R_stat_hist) + tau_R_dyn
# --- PLOTTING: dinamica_task2.png ---
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
colors = plt.cm.tab10(np.linspace(0, 1, 7))
labels = [f'$q_{i}$' for i in range(1, 8)]

for i in range(7):
    ax1.plot(time_steps, tau_L_tot[:, i], color=colors[i], linewidth=1.5, label=labels[i])
    ax2.plot(time_steps, tau_R_tot[:, i], color=colors[i], linewidth=1.5, label=labels[i])

ax1.axvline(x=1.0, color='black', linestyle='--', linewidth=1.5, alpha=0.7)
ax2.axvline(x=1.0, color='black', linestyle='--', linewidth=1.5, alpha=0.7)

ax1.set_title("(a) Braccio Sinistro (Task 2)", fontsize=12, fontweight='bold')
ax1.set_xlabel("Tempo [s]")
ax1.set_ylabel(r"Coppia $\tau$ [Nm]")
ax1.grid(True, linestyle='--', alpha=0.6)

ax2.set_title("(b) Braccio Destro (Task 2)", fontsize=12, fontweight='bold')
ax2.set_xlabel("Tempo [s]")
ax2.set_ylabel(r"Coppia $\tau$ [Nm]")
ax2.grid(True, linestyle='--', alpha=0.6)

lines, labels = ax1.get_legend_handles_labels()
fig.legend(lines, labels, loc='lower center', ncol=7, bbox_to_anchor=(0.5, -0.03), fontsize=11, frameon=False)
plt.tight_layout()
plt.savefig("dinamica_task2.png", dpi=300, bbox_inches='tight')
plt.show()

# --- PLOTTING: dinamica_task2_split.png ---
variances = np.var(tau_R_tot[100:, :], axis=0)
most_stressed_joint = np.argmax(variances)

fig2, ax_split = plt.subplots(figsize=(9, 5))
ax_split.plot(time_steps, tau_R_tot[:, most_stressed_joint], color='darkred', linewidth=2,
              label=r'Coppia totale $\tau$')
ax_split.plot(time_steps, np.array(tau_R_stat_hist)[:, most_stressed_joint], color='navy', linestyle='--', linewidth=2,
              label=r'Comp. gravitazionale $\tau_{stat}$')

ax_split.axvline(x=1.0, color='black', linestyle=':', linewidth=1.5, alpha=0.7)
ax_split.text(0.5, ax_split.get_ylim()[1] * 0.9, 'Sollevamento', ha='center', fontsize=11)
ax_split.text(2.0, ax_split.get_ylim()[1] * 0.9, 'Shaking', ha='center', fontsize=11)

ax_split.set_title(f"Giunto più sollecitato (q_{most_stressed_joint + 1}) del Braccio Destro", fontsize=12,
                   fontweight='bold')
ax_split.set_xlabel("Tempo [s]", fontsize=11)
ax_split.set_ylabel(r"Coppia [Nm]", fontsize=11)
ax_split.legend(fontsize=11)
ax_split.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.savefig("dinamica_task2_split.png", dpi=300, bbox_inches='tight')
plt.show()
