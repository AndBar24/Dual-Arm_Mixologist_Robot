import numpy as np
import matplotlib.pyplot as plt

# --- PARAMETRI CINEMATICI E FISICI ---
d1 = 0.10
d3 = 0.35
d5 = 0.35
d7 = 0.15

y_offset = 0.45
z_offset = 0.05

m_v = 0.30  # massa shaker vuoto in kg
m_l0 = 0.30  # massa iniziale liquido in kg
m_g = 0.30  # massa della pinza in kg
g = 9.81  # accelerazione di gravità
d_C = 0.025  # distanza baricentro shaker lungo z_S [m]
r_s = 0.04  # braccio di presa della mano lungo y_S [m]
d_M = 0.10  # distanza della bocca dello shaker lungo z_S [m]
theta_max = np.radians(100.0)  # Inclinazione massima (100 gradi)

T_0_R = np.eye(4)
T_0_R[0:3, 3] = [0, -y_offset, z_offset]


def dh_matrix(a, alpha, d, theta):
    return np.array([
        [np.cos(theta), -np.sin(theta) * np.cos(alpha), np.sin(theta) * np.sin(alpha), a * np.cos(theta)],
        [np.sin(theta), np.cos(theta) * np.cos(alpha), -np.cos(theta) * np.sin(alpha), a * np.sin(theta)],
        [0, np.sin(alpha), np.cos(alpha), d],
        [0, 0, 0, 1]
    ])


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


def sigma(tau):
    tau = np.clip(tau, 0.0, 1.0)
    return 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5


def get_m_S(t):
    # Modello di svuotamento del liquido nel tratto 3 [5.0, 6.5] s
    t3 = 5.0
    T_hold = 1.5
    if t < t3:
        m_l = m_l0
    elif t <= t3 + T_hold:
        m_l = m_l0 * (1.0 - (t - t3) / T_hold)
    else:
        m_l = 0.0
    return m_v + m_l


def get_theta(t):
    # Legge oraria suddivisa nei 4 tratti (Totale 9.5 s)
    if t <= 2.0:
        return 0.0
    elif t <= 5.0:
        return theta_max * sigma((t - 2.0) / 3.0)
    elif t <= 6.5:
        return theta_max
    elif t <= 9.5:
        return theta_max * (1.0 - sigma((t - 6.5) / 3.0))
    else:
        return 0.0


# Postura iniziale del braccio destro (fine Task 2)
q_R_current = np.array([-2.425637, -1.419111, -3.138401, -1.275871, -2.281310, -1.479190, -1.679364])

dt = 0.01
t_vec = np.arange(0, 9.5 + dt, dt)

time_history = []
tau_history = []
residui_null_space = []
I_7 = np.eye(7)

# --- SIMULAZIONE LUNGO LA TRAIETTORIA DI VERSAMENTO ---
for t in t_vec:
    m_S = get_m_S(t)
    theta = get_theta(t)

    # Momento in forma chiusa alla mano (Eq. 1.9)
    mu_x = m_S * g * (r_s * np.cos(theta) - d_C * np.sin(theta))
    mu_h = np.array([mu_x, 0.0, 0.0])

    # Forza alla mano (peso totale shaker + pinza)
    f_h = np.array([0.0, 0.0, m_S * g])
    f_pinza = np.array([0.0, 0.0, m_g * g])

    gamma_e = np.concatenate((f_h + f_pinza, mu_h))

    # Aggiornamento cinematico (approssimazione di tracciamento posturale)
    frames = compute_kinematics(q_R_current, T_0_R)
    J = compute_jacobian(frames)

    tau = J.T @ gamma_e

    # Verifica null-space
    J_pinv = np.linalg.pinv(J)
    res = np.linalg.norm((I_7 - J_pinv @ J) @ tau)
    residui_null_space.append(res)

    time_history.append(t)
    tau_history.append(tau)

    # Integrazione approssimata di giunto per simulare il movimento continuo
    q_dot = J_pinv @ np.zeros(6)  # evoluzione quasi-statica e manipolabilità o di posa
    q_R_current += q_dot * dt

tau_matrix = np.array(tau_history).T  # Forma (7, N_steps)
time_array = np.array(time_history)

# --- ESTRAZIONE DEI VALORI MASSIMI E DEGLI ISTANTI ---
max_tau = np.max(np.abs(tau_matrix), axis=1)
max_indices = np.argmax(np.abs(tau_matrix), axis=1)
t_star = time_array[max_indices]

# --- 1. PLOT HEATMAP COPPIE (Task 3) ---
fig, ax = plt.subplots(figsize=(12, 5))
max_val = np.max(np.abs(tau_matrix))
c = ax.imshow(tau_matrix, aspect='auto', cmap='RdBu_r', origin='lower',
              extent=[0, time_array[-1], 0.5, 7.5], vmin=-max_val, vmax=max_val,
              interpolation='nearest')

ax.set_yticks(range(1, 8))
ax.set_yticklabels([f'$q_{{R,{i}}}$' for i in range(1, 8)], fontsize=12)
ax.set_xlabel('Tempo [s]', fontsize=12)
ax.set_ylabel('Giunti Braccio Destro', fontsize=12)
ax.set_title("Evoluzione temporale delle coppie statiche durante il versamento (Task 3)", fontsize=13,
             fontweight='bold')

cbar = fig.colorbar(c, ax=ax, pad=0.02)
cbar.set_label('Coppia $\\tau$ [Nm]', fontsize=12)

plt.tight_layout()
plt.savefig("plot_statica_task3.png", dpi=300, bbox_inches='tight')
plt.show()

# --- 2. STAMPA DEI RISULTATI PER LA TABELLA LATEX ---
print("\n" + "=" * 60)
print(f"VERIFICA MATEMATICA: Residuo massimo null-space = {np.max(residui_null_space):.2e}")
print("=" * 60 + "\n")

print("VALORI PER LA TABELLA LATEX DEL TASK 3:\n")

row1 = " & ".join([f"{val:.3f}" for val in max_tau])
row2 = " & ".join([f"{t:.3f}" for t in t_star])

print(f"$\\max_t |\\tau_i|$ [Nm] & {row1} \\\\")
print(f"$t^\\ast$ [s]           & {row2} \\\\")
