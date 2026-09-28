import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

d1 = 0.10
d3 = 0.35
d5 = 0.35
d7 = 0.15

y_offset = 0.45
z_offset = 0.05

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
        z_i = frames[i][0:3, 2]
        p_i = frames[i][0:3, 3]

        J_P = np.cross(z_i, p_e - p_i)
        J_O = z_i

        J[0:3, i] = J_P
        J[3:6, i] = J_O
    return J

# --- 2. TASK 1: FASE DI RAGGIUNGIMENTO ---
q_R_0 = np.array([np.pi / 2, -np.pi / 10, 0, -np.pi / 1.7, 0, -np.pi / 4, 0])
q = q_R_0.copy()

frames_init = compute_kinematics(q_R_0, T_0_R)
p_e_0 = frames_init[-1][0:3, 3]
print(f"Posizione iniziale p_e^(0) = [{p_e_0[0]:.4f}, {p_e_0[1]:.4f}, {p_e_0[2]:.4f}] m\n")

p_des = np.array([0.40, -0.20, 0.65])

# Orientamento frontale (punta verso +X globale)
R_des = np.array([
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1]
])

# Guadagni bilanciati per evitare contorsioni
K = np.diag([15, 15, 15, 5, 5, 5])

k_dls = 0.03
k_n = 0.5
dt = 0.01
N_max = 3000

tol_p = 5e-3
tol_o = 5e-3

print("Inizio fase di raggiungimento...")
for iter_idx in range(N_max):
    frames = compute_kinematics(q, T_0_R)
    T_e = frames[-1]
    p_e = T_e[0:3, 3]
    R_e = T_e[0:3, 0:3]

    e_p = p_des - p_e

    n_e, s_e, a_e = R_e[:, 0], R_e[:, 1], R_e[:, 2]
    n_d, s_d, a_d = R_des[:, 0], R_des[:, 1], R_des[:, 2]
    e_o = 0.5 * (np.cross(n_e, n_d) + np.cross(s_e, s_d) + np.cross(a_e, a_d))

    e = np.concatenate((e_p, e_o))

    norm_ep = np.linalg.norm(e_p)
    norm_eo = np.linalg.norm(e_o)

    if norm_ep < tol_p and norm_eo < tol_o:
        print(f"\n--- CONVERGENZA RAGGIUNTA ---")
        print(f"Iterazioni: {iter_idx}")
        print(f"||e_p|| = {norm_ep:.2e} m")
        print(f"||e_o|| = {norm_eo:.2e}")
        break

    J = compute_jacobian(frames)
    J_dls = J.T @ np.linalg.inv(J @ J.T + (k_dls ** 2) * np.eye(6))

    I7 = np.eye(7)
    q_dot = J_dls @ K @ e + (I7 - J_dls @ J) @ (k_n * (q_R_0 - q))
    q = q + q_dot * dt
else:
    print("Limite massimo di iterazioni raggiunto.")

q_R_final = q.copy()

print(f"Posizione finale p_e = [{p_e[0]:.4f}, {p_e[1]:.4f}, {p_e[2]:.4f}] m")
# Normalizzazione angoli tra -180 e 180 gradi
q_deg = (np.degrees(q_R_final) + 180) % 360 - 180
for i in range(7):
    print(f"q_{{R,{i + 1}}} &= {q_deg[i]:.2f}^\\circ,")

frames_R_rest = compute_kinematics(q_R_0, T_0_R)
frames_R_final = compute_kinematics(q_R_final, T_0_R)

q_L_0 = np.array([-np.pi / 2, -np.pi / 10, 0, -np.pi / 1.7, 0, -np.pi / 4, 0])
frames_L_rest = compute_kinematics(q_L_0, T_0_L)

# --- 3. CREAZIONE DEL PLOT ---
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

def plot_arm(frames, label, color_links, color_tcp, alpha_val=1.0):
    pts = np.array([T[0:3, 3] for T in frames])

    ax.plot(pts[:-1, 0], pts[:-1, 1], pts[:-1, 2], color=color_links, linewidth=2.5,
            marker='o', markerfacecolor='white', markeredgecolor=color_links, markersize=5, alpha=alpha_val)


    T_tcp = frames[-1]
    L7_gripper = 0.15
    w = 0.10
    palm_depth = L7_gripper * 0.5

    gripper_local = np.array([
        [0, -w / 2, 0, 1],
        [0, -w / 2, -palm_depth, 1],
        [0, w / 2, -palm_depth, 1],
        [0, w / 2, 0, 1]
    ])
    gripper_global = (T_tcp @ gripper_local.T).T

    ax.plot(gripper_global[:, 0], gripper_global[:, 1], gripper_global[:, 2],
            color=color_tcp, linewidth=3.0, alpha=alpha_val)

    palm_center_global = (T_tcp @ np.array([0, 0, -palm_depth, 1]))[0:3]
    wrist_pos = pts[-2]
    ax.plot([wrist_pos[0], palm_center_global[0]],
            [wrist_pos[1], palm_center_global[1]],
            [wrist_pos[2], palm_center_global[2]], color=color_tcp, linewidth=3.0, alpha=alpha_val)

    tcp_pos = pts[-1]
    ax.text(tcp_pos[0], tcp_pos[1], tcp_pos[2] + 0.15, label, fontsize=9, fontweight='bold',
            bbox=dict(facecolor='white', edgecolor='gray', alpha=0.8, boxstyle='round,pad=0.3'),
            ha='center')

plot_arm(frames_R_final, 'Braccio Destro', color_links='black', color_tcp='dimgray', alpha_val=1.0)
plot_arm(frames_L_rest, 'Braccio Sinistro', color_links='black', color_tcp='dimgray', alpha_val=1.0)

ax.plot([p_des[0]], [p_des[1]], [p_des[2]], marker='x', color='red', markersize=8, label='Target (p_des)')
ax.plot([0], [0], [0], marker='s', color='black', markersize=6)
ax.text(0.0, 0, -0.1, 'Centro Bancone', fontsize=9, fontweight='bold', ha='center')

# --- 4. IMPOSTAZIONI GRAFICHE ---
ax.set_title('Task 1: Saluto con la mano destra', fontsize=11, fontweight='bold')
ax.set_xlabel('X [m]')
ax.set_ylabel('Y [m]')
ax.set_zlabel('Z [m]')

ax.set_xlim([-0.4, 0.6])
ax.set_ylim([-0.8, 0.8])
ax.set_zlim([0, 1.0])
ax.set_box_aspect([1.0, 1.6, 1.0])

ax.xaxis.pane.fill = False
ax.yaxis.pane.fill = False
ax.zaxis.pane.fill = False
ax.grid(color='lightgray', linestyle='--', linewidth=0.5)

ax.view_init(elev=20, azim=40)
plt.tight_layout()

legend_elements = [
    Line2D([0], [0], color='black', linewidth=2.5, label='Robot'),
    Line2D([0], [0], marker='x', color='red', linestyle='None', markersize=8, label='Target')
]
ax.legend(handles=legend_elements, loc='upper right', fontsize=9, frameon=True, facecolor='white', framealpha=0.9)

f_wave = 0.5  # Frequenza in Hz
A_wave = np.radians(25)  # Ampiezza di 25 gradi
t_total = 6.0  # 3 cicli completi a 0.5 Hz richiedono 6 secondi
time_steps = np.linspace(0, t_total, int(t_total / dt))

# Il giunto 5 corrisponde all'indice 4 dell'array
q_R_5_base = q_R_final[4]
q_wave = q_R_final.copy()
p_wave_trajectory = []

for t in time_steps:
    # Legge di moto sinusoidale imposta direttamente sul giunto 5
    q_wave[4] = q_R_5_base + A_wave * np.sin(2 * np.pi * f_wave * t)

    # Calcola la cinematica diretta per tracciare lo spostamento della mano
    frames_wave = compute_kinematics(q_wave, T_0_R)
    p_wave_trajectory.append(frames_wave[-1][0:3, 3])

p_wave_trajectory = np.array(p_wave_trajectory)

# Aggiungiamo la traiettoria (l'arco descritto dalla pinza) al grafico 3D
ax.plot(p_wave_trajectory[:, 0], p_wave_trajectory[:, 1], p_wave_trajectory[:, 2],
        color='orange', linewidth=2.0, linestyle=':', label='Traiettoria Saluto')

# Aggiorniamo la legenda per includere la traiettoria
legend_elements.append(Line2D([0], [0], color='orange', linewidth=2.0, linestyle=':', label='Traiettoria'))
ax.legend(handles=legend_elements, loc='upper right', fontsize=9, frameon=True, facecolor='white', framealpha=0.9)
f_wave = 0.5  # Frequenza in Hz
A_wave = np.radians(25)  # Ampiezza di 25 gradi
t_total = 6.0  # 3 cicli completi a 0.5 Hz richiedono 6 secondi
time_steps = np.linspace(0, t_total, int(t_total / dt))

# Il giunto 5 corrisponde all'indice 4 dell'array
q_R_5_base = q_R_final[4]
q_wave = q_R_final.copy()
p_wave_trajectory = []

for t in time_steps:
    # Legge di moto sinusoidale imposta direttamente sul giunto 5
    q_wave[4] = q_R_5_base + A_wave * np.sin(2 * np.pi * f_wave * t)

    # Calcola la cinematica diretta per tracciare lo spostamento della mano
    frames_wave = compute_kinematics(q_wave, T_0_R)
    p_wave_trajectory.append(frames_wave[-1][0:3, 3])

p_wave_trajectory = np.array(p_wave_trajectory)

# Aggiungiamo la traiettoria (l'arco descritto dalla pinza) al grafico 3D
ax.plot(p_wave_trajectory[:, 0], p_wave_trajectory[:, 1], p_wave_trajectory[:, 2],
        color='orange', linewidth=2.0, linestyle=':', label='Traiettoria Saluto')

# Aggiorniamo la legenda per includere la traiettoria
ax.legend(handles=legend_elements, loc='upper right', fontsize=9, frameon=True, facecolor='white', framealpha=0.9)


plt.savefig("plot_saluto.png", dpi=300, bbox_inches='tight')
plt.show()