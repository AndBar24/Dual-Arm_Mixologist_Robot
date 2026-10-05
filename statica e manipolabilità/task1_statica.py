import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# --- PARAMETRI CINEMATICI E FISICI ---
d1 = 0.10
d3 = 0.35
d5 = 0.35
d7 = 0.15

y_offset = 0.45
z_offset = 0.05

m_g = 0.30  # massa della pinza in kg
g = 9.81    # accelerazione di gravità
# Carico alla mano: solo forza peso della pinza, lungo l'asse Z positivo della base
gamma_e = np.array([0, 0, m_g * g, 0, 0, 0])

def dh_matrix(a, alpha, d, theta):
    return np.array([
        [np.cos(theta), -np.sin(theta) * np.cos(alpha), np.sin(theta) * np.sin(alpha), a * np.cos(theta)],
        [np.sin(theta),  np.cos(theta) * np.cos(alpha), -np.cos(theta) * np.sin(alpha), a * np.sin(theta)],
        [0,             np.sin(alpha),                  np.cos(alpha),                  d],
        [0,             0,                              0,                              1]
    ])

T_0_R = np.eye(4)
T_0_R[0:3, 3] = [0, -y_offset, z_offset]

def compute_kinematics(q, T_base):
    dh_table = [
        [0, -np.pi / 2, d1, q[0]],
        [0,  np.pi / 2,  0, q[1]],
        [0, -np.pi / 2, d3, q[2]],
        [0,  np.pi / 2,  0, q[3]],
        [0, -np.pi / 2, d5, q[4]],
        [0,  np.pi / 2,  0, q[5]],
        [0,          0, d7, q[6]]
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
        J_P = np.cross(z_i, p_e - p_i)
        J_O = z_i
        J[0:3, i] = J_P
        J[3:6, i] = J_O
    return J

# --- CONFIGURAZIONI INIZIALI E TARGET ---
q_R_0 = np.array([np.pi / 2, -np.pi / 10, 0, -np.pi / 1.7, 0, -np.pi / 4, 0])
q = q_R_0.copy()

p_des = np.array([0.40, -0.20, 0.65])
R_des = np.eye(3)

# Calcolo Coppia Riposo (q_R_0)
frames_riposo = compute_kinematics(q_R_0, T_0_R)
J_riposo = compute_jacobian(frames_riposo)
tau_riposo = J_riposo.T @ gamma_e

# Variabili per la simulazione e il log
K = np.diag([15, 15, 15, 5, 5, 5])
k_dls = 0.03
k_n = 0.5
dt = 0.01
N_max = 3000
tol_p = 5e-3
tol_o = 5e-3

time_history = []
tau_history = []
residui_null_space = []  # Lista per il salvataggio dei residui
current_time = 0.0
I_7 = np.eye(7)

# --- FASE 1: RAGGIUNGIMENTO ---
for iter_idx in range(N_max):
    frames = compute_kinematics(q, T_0_R)
    J = compute_jacobian(frames)
    tau_corrente = J.T @ gamma_e

    # VERIFICA MATEMATICA (4.3): Proiezione nel null-space
    J_pinv = np.linalg.pinv(J)
    vettore_residuo = (I_7 - J_pinv @ J) @ tau_corrente
    residui_null_space.append(np.linalg.norm(vettore_residuo))

    # Salva tempo e coppie
    time_history.append(current_time)
    tau_history.append(tau_corrente)

    T_e = frames[-1]
    p_e, R_e = T_e[0:3, 3], T_e[0:3, 0:3]
    e_p = p_des - p_e

    n_e, s_e, a_e = R_e[:, 0], R_e[:, 1], R_e[:, 2]
    n_d, s_d, a_d = R_des[:, 0], R_des[:, 1], R_des[:, 2]
    e_o = 0.5 * (np.cross(n_e, n_d) + np.cross(s_e, s_d) + np.cross(a_e, a_d))
    e = np.concatenate((e_p, e_o))

    if np.linalg.norm(e_p) < tol_p and np.linalg.norm(e_o) < tol_o:
        break

    J_dls = J.T @ np.linalg.inv(J @ J.T + (k_dls ** 2) * np.eye(6))
    q_dot = J_dls @ K @ e + (I_7 - J_dls @ J) @ (k_n * (q_R_0 - q))
    q = q + q_dot * dt
    current_time += dt

q_R_final = q.copy()
tau_saluto = J.T @ gamma_e
tempo_fine_raggiungimento = current_time

# --- FASE 2: SALUTO (Waving) ---
f_wave = 0.5
A_wave = np.radians(25)
t_wave_total = 6.0
time_steps_wave = np.linspace(0, t_wave_total, int(t_wave_total / dt))
q_R_5_base = q_R_final[4]

for t in time_steps_wave:
    q_wave = q_R_final.copy()
    q_wave[4] = q_R_5_base + A_wave * np.sin(2 * np.pi * f_wave * t)

    frames_wave = compute_kinematics(q_wave, T_0_R)
    J_wave = compute_jacobian(frames_wave)
    tau_corrente_wave = J_wave.T @ gamma_e

    # VERIFICA MATEMATICA (4.3): Proiezione nel null-space
    J_pinv_wave = np.linalg.pinv(J_wave)
    vettore_residuo_wave = (I_7 - J_pinv_wave @ J_wave) @ tau_corrente_wave
    residui_null_space.append(np.linalg.norm(vettore_residuo_wave))

    current_time += dt
    time_history.append(current_time)
    tau_history.append(tau_corrente_wave)

# --- PLOT HEATMAP COPPIE ---
tau_matrix = np.array(tau_history).T  # Forma: (7, N_steps)
time_array = np.array(time_history)

fig, ax = plt.subplots(figsize=(12, 6))

# Troviamo il valore assoluto massimo per centrare la mappa dei colori sullo zero (bianco)
max_tau = np.max(np.abs(tau_matrix))

# Tracciamo la heatmap senza interpolazione
c = ax.imshow(tau_matrix, aspect='auto', cmap='RdBu_r', origin='lower',
              extent=[0, time_array[-1], 0.5, 7.5], vmin=-max_tau, vmax=max_tau,
              interpolation='nearest')

# Linea di demarcazione tra le due fasi
ax.axvline(x=tempo_fine_raggiungimento, color='black', linestyle='--', linewidth=2)
ax.text(tempo_fine_raggiungimento / 2, 7.8, 'Fase 1: Raggiungimento', ha='center', va='bottom', fontweight='bold')
ax.text(tempo_fine_raggiungimento + (t_wave_total / 2), 7.8, 'Fase 2: Saluto', ha='center', va='bottom',
        fontweight='bold')

# Etichette assi
ax.set_yticks(range(1, 8))
ax.set_yticklabels([f'$q_{i}$' for i in range(1, 8)], fontsize=12)
ax.set_xlabel('Tempo [s]', fontsize=12)
ax.set_ylabel('Giunti', fontsize=12)

# Colorbar
cbar = fig.colorbar(c, ax=ax, pad=0.02)
cbar.set_label('Coppia $\\tau$ [Nm]', fontsize=12)

plt.tight_layout()
plt.savefig("heatmap_statica_task1.png", dpi=300, bbox_inches='tight')
plt.show()

# --- STAMPA RISULTATI VERIFICA E TABELLA LATEX ---
max_residuo = np.max(residui_null_space)
print(f"\nVERIFICA MATEMATICA: Il residuo massimo nel null-space durante l'intera simulazione è {max_residuo:.2e}\n")

def format_row(name, tau_array):
    values = " & ".join([f"{val:.3f}" for val in tau_array])
    return f"{name} & {values} \\\\"

print("Copia e incolla il seguente blocco nel tuo documento LaTeX:\n")
print(r"\begin{table}[H]")
print(r"\centering")
print(r"\caption{Coppie statiche [Nm] del braccio destro nel Task~1, per il solo peso della pinza.}")
print(r"\label{tab:statica_task1}")
print(r"\begin{tabular}{lccccccc}")
print(r"\toprule")
print(r"Configurazione & $\tau_1$ & $\tau_2$ & $\tau_3$ & $\tau_4$ & $\tau_5$ & $\tau_6$ & $\tau_7$ \\")
print(r"\midrule")
print(format_row(r"Riposo $q_R^{(0)}$", tau_riposo))
print(format_row(r"Saluto $q_R^{(1)}$", tau_saluto))
print(r"\bottomrule")
print(r"\end{tabular}")
print(r"\end{table}")
