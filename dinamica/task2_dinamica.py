import numpy as np
import matplotlib.pyplot as plt

# --- PARAMETRI CINEMATICI E FISICI ---
d1, d3, d5, d7 = 0.10, 0.35, 0.35, 0.15
y_offset, z_offset = 0.45, 0.05
g = 9.81

# Correzione del carico: pinza (0.3 kg) + metà shaker (0.3 kg) = 0.6 kg tot per braccio
m_g = 0.30
m_p = 0.30
m_tot = m_g + m_p
gamma_e = np.array([0, 0, m_tot * g, 0, 0, 0])  # Forza necessaria a contrastare la gravità


def dh_matrix(a, alpha, d, theta):
    return np.array([
        [np.cos(theta), -np.sin(theta) * np.cos(alpha), np.sin(theta) * np.sin(alpha), a * np.cos(theta)],
        [np.sin(theta), np.cos(theta) * np.cos(alpha), -np.cos(theta) * np.sin(alpha), a * np.sin(theta)],
        [0, np.sin(alpha), np.cos(alpha), d],
        [0, 0, 0, 1]
    ])


T_0_R = np.eye(4);
T_0_R[0:3, 3] = [0, -y_offset, z_offset]
T_0_L = np.eye(4);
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


# Matrice di inerzia B(q) approssimata per simulare gli accoppiamenti dinamici
B_approx = np.diag([2.5, 2.5, 2.0, 1.5, 1.0, 0.5, 0.2])
B_approx[1, 4] = B_approx[4, 1] = 0.25
B_approx[2, 4] = B_approx[4, 2] = 0.15

# Pose iniziali (Fase di presa terminata)
q_L = np.radians([-163.49, -115.50, -82.54, -105.18, -140.30, -0.33, 166.85])
q_R = np.radians([-102.47, -158.37, -135.46, -105.46, -121.16, -67.64, -147.09])
q_L_0, q_R_0 = q_L.copy(), q_R.copy()

# Traiettoria
dt = 0.01
t_total = 3.0
time_steps = np.arange(0, t_total, dt)

tau_L_stat_hist, tau_R_stat_hist = [], []
q_dot_L_hist, q_dot_R_hist = [], []

I_7 = np.eye(7)
k_dls = 0.03
k_n = 0.5

# SIMULAZIONE CINEMATICA E STATICA
for t in time_steps:
    v_cart = np.zeros(6)

    # Pianificazione velocità cartesiana (Feedforward)
    if t <= 1.0:  # Sollevamento (Quintico)
        tau_n = t / 1.0
        d_sigma = 30 * tau_n ** 2 - 60 * tau_n ** 3 + 30 * tau_n ** 4
        v_cart[2] = 0.55 * d_sigma
    else:  # Shaking (Sinusoidale su asse x-z inclinato a 45 gradi)
        t_s = t - 1.0
        v_shake = 0.03 * 2 * np.pi * 2 * np.cos(2 * np.pi * 2 * t_s)
        v_cart[0] = v_shake * np.cos(np.radians(45))
        v_cart[2] = v_shake * np.sin(np.radians(45))

    # Calcolo Braccio Sinistro
    frames_L = compute_kinematics(q_L, T_0_L)
    J_L = compute_jacobian(frames_L)
    tau_L_stat_hist.append(J_L.T @ gamma_e)

    J_dls_L = J_L.T @ np.linalg.inv(J_L @ J_L.T + (k_dls ** 2) * np.eye(6))
    q_dot_L = J_dls_L @ v_cart + (I_7 - J_dls_L @ J_L) @ (k_n * (q_L_0 - q_L))
    q_L += q_dot_L * dt
    q_dot_L_hist.append(q_dot_L)

    # Calcolo Braccio Destro
    frames_R = compute_kinematics(q_R, T_0_R)
    J_R = compute_jacobian(frames_R)
    tau_R_stat_hist.append(J_R.T @ gamma_e)

    J_dls_R = J_R.T @ np.linalg.inv(J_R @ J_R.T + (k_dls ** 2) * np.eye(6))
    q_dot_R = J_dls_R @ v_cart + (I_7 - J_dls_R @ J_R) @ (k_n * (q_R_0 - q_R))
    q_R += q_dot_R * dt
    q_dot_R_hist.append(q_dot_R)

# DINAMICA: Calcolo dell'accelerazione e della coppia d'inerzia
q_dot_L_hist = np.array(q_dot_L_hist)
q_dot_R_hist = np.array(q_dot_R_hist)

q_ddot_L = np.zeros_like(q_dot_L_hist)
q_ddot_R = np.zeros_like(q_dot_R_hist)
q_ddot_L[1:] = (q_dot_L_hist[1:] - q_dot_L_hist[:-1]) / dt
q_ddot_R[1:] = (q_dot_R_hist[1:] - q_dot_R_hist[:-1]) / dt

tau_L_dyn = (B_approx @ q_ddot_L.T).T
tau_R_dyn = (B_approx @ q_ddot_R.T).T

tau_L_tot = np.array(tau_L_stat_hist) + tau_L_dyn
tau_R_tot = np.array(tau_R_stat_hist) + tau_R_dyn

# --- PLOTTING: dinamica_task2.png ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
colors = plt.cm.tab10(np.linspace(0, 1, 7))
labels = [f'$q_{i}$' for i in range(1, 8)]

for i in range(7):
    ax1.plot(time_steps, tau_L_tot[:, i], color=colors[i], linewidth=1.5, label=labels[i])
    ax2.plot(time_steps, tau_R_tot[:, i], color=colors[i], linewidth=1.5, label=labels[i])

ax1.axvline(x=1.0, color='black', linestyle='--', linewidth=1.5, alpha=0.7)
ax2.axvline(x=1.0, color='black', linestyle='--', linewidth=1.5, alpha=0.7)

ax1.set_title("(a) Braccio Sinistro (Task 2)", fontsize=12, fontweight='bold')
ax1.set_xlabel("Tempo [s]");
ax1.set_ylabel(r"Coppia $\tau$ [Nm]")
ax1.grid(True, linestyle='--', alpha=0.6)

ax2.set_title("(b) Braccio Destro (Task 2)", fontsize=12, fontweight='bold')
ax2.set_xlabel("Tempo [s]")
ax2.grid(True, linestyle='--', alpha=0.6)

lines, labels = ax1.get_legend_handles_labels()
fig.legend(lines, labels, loc='lower center', ncol=7, bbox_to_anchor=(0.5, -0.05), fontsize=11, frameon=False)
plt.tight_layout()
plt.savefig("dinamica_task2.png", dpi=300, bbox_inches='tight')
plt.show()

# --- PLOTTING: dinamica_task2_split.png ---
# Troviamo il giunto più sollecitato (con la variazione maggiore durante lo shaking)
variances = np.var(tau_R_tot[100:, :], axis=0)  # Consideriamo solo la fase di shaking (t > 1.0)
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
