import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# --- 1. PARAMETRI DH E SETUP BASE ---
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
        T_curr = T_curr @ dh_matrix(*row)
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


def orientation_error(R_e, R_d):
    n_e, s_e, a_e = R_e[:, 0], R_e[:, 1], R_e[:, 2]
    n_d, s_d, a_d = R_d[:, 0], R_d[:, 1], R_d[:, 2]
    return 0.5 * (np.cross(n_e, n_d) + np.cross(s_e, s_d) + np.cross(a_e, a_d))


# --- 2. SETUP CONTROLLO CLIK ---
q_L_0 = np.array([-np.pi / 2, -np.pi / 10, 0, -np.pi / 1.7, 0, -np.pi / 4, 0])
q_R_0 = np.array([np.pi / 2, -np.pi / 10, 0, -np.pi / 1.7, 0, -np.pi / 4, 0])

K = np.diag([25, 25, 25, 8, 8, 8])
k_dls = 0.03
k_n = 0.5
dt = 0.05
N_max = 500
tol_p, tol_o = 5e-3, 5e-3


def clik_step(q, q0_ref, T_base, p_des, R_des, v_ff=np.zeros(6), dt_step=dt):
    frames = compute_kinematics(q, T_base)
    T_e = frames[-1]
    p_e, R_e = T_e[0:3, 3], T_e[0:3, 0:3]

    e_p = p_des - p_e
    e_o = orientation_error(R_e, R_des)
    e = np.concatenate((e_p, e_o))

    J = compute_jacobian(frames)
    J_dls = J.T @ np.linalg.inv(J @ J.T + (k_dls ** 2) * np.eye(6))

    q_dot = J_dls @ (v_ff + K @ e) + (np.eye(7) - J_dls @ J) @ (k_n * (q0_ref - q))
    return q + q_dot * dt_step, np.linalg.norm(e_p), np.linalg.norm(e_o), p_e


# --- 3. FASE 1: PRESA BIMANUALE (Z=0) ---
print("========================================")
print(" FASE 1: PRESA SUL BANCONE (z=0)")
print("========================================")

r_s = 0.04
p_S = np.array([0.30, 0.0, 0.0])

p_grasp_L = p_S + np.array([0, r_s, 0])
p_grasp_R = p_S + np.array([0, -r_s, 0])

a_L, s_L = np.array([0, -1, 0]), np.array([0, 0, 1]);
n_L = np.cross(s_L, a_L)
a_R, s_R = np.array([0, 1, 0]), np.array([0, 0, 1]);
n_R = np.cross(s_R, a_R)
R_grasp_L = np.column_stack((n_L, s_L, a_L))
R_grasp_R = np.column_stack((n_R, s_R, a_R))

q_L, q_R = q_L_0.copy(), q_R_0.copy()

for it in range(N_max):
    q_L, ep_L, eo_L, p_eL = clik_step(q_L, q_L_0, T_0_L, p_grasp_L, R_grasp_L)
    if ep_L < tol_p and eo_L < tol_o:
        it_L = it + 1
        break

for it in range(N_max):
    q_R, ep_R, eo_R, p_eR = clik_step(q_R, q_R_0, T_0_R, p_grasp_R, R_grasp_R)
    if ep_R < tol_p and eo_R < tol_o:
        it_R = it + 1
        break

# ... (fine del ciclo for della Fase 1)

q_L_grasp, q_R_grasp = q_L.copy(), q_R.copy()
T_L_grasp = compute_kinematics(q_L_grasp, T_0_L)[-1]
T_R_grasp = compute_kinematics(q_R_grasp, T_0_R)[-1]
d_grasp = np.linalg.norm(T_L_grasp[0:3, 3] - T_R_grasp[0:3, 3])

# ... (fine del ciclo for della Fase 1)

q_L_grasp, q_R_grasp = q_L.copy(), q_R.copy()
T_L_grasp = compute_kinematics(q_L_grasp, T_0_L)[-1]
T_R_grasp = compute_kinematics(q_R_grasp, T_0_R)[-1]
d_grasp = np.linalg.norm(T_L_grasp[0:3, 3] - T_R_grasp[0:3, 3])

print(f"Braccio sx: {it_L} iterazioni, ||e_p||={ep_L:.2e} m, ||e_o||={eo_L:.2e}")
q_L_deg = (np.degrees(q_L_grasp) + 180) % 360 - 180
print("q_L [deg]:", [f"{x:.2f}" for x in q_L_deg])

print(f"\nBraccio dx: {it_R} iterazioni, ||e_p||={ep_R:.2e} m, ||e_o||={eo_R:.2e}")
q_R_deg = (np.degrees(q_R_grasp) + 180) % 360 - 180
print("q_R [deg]:", [f"{x:.2f}" for x in q_R_deg])
print(f"\nDistanza tra le mani: {d_grasp:.6f} m (nominale {2*r_s:.6f} m)\n")


# --- 4. PREPARAZIONE REGISTRAZIONE TRAIETTORIE ---
traj_S = []
traj_L = []
traj_R = []

# --- 5. FASE 2: SOLLEVAMENTO (Polinomio 5° grado) ---
print("\n========================================")
print(" FASE 2: SOLLEVAMENTO VERTICALE")
print("========================================")

T_S_0 = np.eye(4);
T_S_0[0:3, 3] = p_S
T_hL_S = np.linalg.inv(T_S_0) @ T_L_grasp
T_hR_S = np.linalg.inv(T_S_0) @ T_R_grasp

z_lift = 0.55
T_lift = 1.0
dt_track = 0.005
t = 0.0

max_ep_lift_L, max_ep_lift_R = 0.0, 0.0

while t <= T_lift + 1e-9:
    tau = t / T_lift
    sigma = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
    sigma_dot = (30 * tau ** 2 - 60 * tau ** 3 + 30 * tau ** 4) / T_lift

    p_S_t = p_S + np.array([0, 0, z_lift * sigma])
    v_S_t = np.array([0, 0, z_lift * sigma_dot, 0, 0, 0])

    T_S_t = np.eye(4);
    T_S_t[0:3, 3] = p_S_t
    T_des_L = T_S_t @ T_hL_S
    T_des_R = T_S_t @ T_hR_S

    # Ora recuperiamo epL e epR invece di ignorarli con "_"
    q_L, epL, eoL, p_eL = clik_step(q_L, q_L_0, T_0_L, T_des_L[0:3, 3], T_des_L[0:3, 0:3], v_ff=v_S_t, dt_step=dt_track)
    q_R, epR, eoR, p_eR = clik_step(q_R, q_R_0, T_0_R, T_des_R[0:3, 3], T_des_R[0:3, 0:3], v_ff=v_S_t, dt_step=dt_track)

    max_ep_lift_L = max(max_ep_lift_L, epL)
    max_ep_lift_R = max(max_ep_lift_R, epR)

    traj_S.append(p_S_t.copy())
    traj_L.append(p_eL.copy())
    traj_R.append(p_eR.copy())
    t += dt_track

print(f"Max ||e_p|| sx durante sollevamento: {max_ep_lift_L:.2e} m")
print(f"Max ||e_p|| dx durante sollevamento: {max_ep_lift_R:.2e} m")

# Salviamo la configurazione a fine sollevamento per il secondo plot
q_L_lifted, q_R_lifted = q_L.copy(), q_R.copy()

# --- 6. FASE 3: SHAKING DIAGONALE ---
print("\n========================================")
print(" FASE 3: SHAKING (DIAGONALE xz)")
print("========================================")

p_S_lift = p_S + np.array([0, 0, z_lift])
u_shake = np.array([np.cos(np.pi / 4), 0, np.sin(np.pi / 4)])
A_s = 0.10
f_s = 2.0
T_shake = 2.0
t = 0.0

max_ep_shake_L, max_ep_shake_R = 0.0, 0.0
max_dev_d = 0.0

while t <= T_shake + 1e-9:
    p_S_t = p_S_lift + A_s * np.sin(2 * np.pi * f_s * t) * u_shake
    v_linear = 2 * np.pi * f_s * A_s * np.cos(2 * np.pi * f_s * t) * u_shake
    v_S_t = np.array([v_linear[0], v_linear[1], v_linear[2], 0, 0, 0])

    T_S_t = np.eye(4);
    T_S_t[0:3, 3] = p_S_t
    T_des_L = T_S_t @ T_hL_S
    T_des_R = T_S_t @ T_hR_S

    # Recuperiamo gli errori anche qui
    q_L, epL, eoL, p_eL = clik_step(q_L, q_L_0, T_0_L, T_des_L[0:3, 3], T_des_L[0:3, 0:3], v_ff=v_S_t, dt_step=dt_track)
    q_R, epR, eoR, p_eR = clik_step(q_R, q_R_0, T_0_R, T_des_R[0:3, 3], T_des_R[0:3, 0:3], v_ff=v_S_t, dt_step=dt_track)

    max_ep_shake_L = max(max_ep_shake_L, epL)
    max_ep_shake_R = max(max_ep_shake_R, epR)

    # Calcolo della violazione del vincolo
    d_current = np.linalg.norm(p_eL - p_eR)
    max_dev_d = max(max_dev_d, abs(d_current - d_grasp))

    traj_S.append(p_S_t.copy())
    traj_L.append(p_eL.copy())
    traj_R.append(p_eR.copy())
    t += dt_track

print(f"Max ||e_p|| sx durante lo shaking: {max_ep_shake_L:.2e} m")
print(f"Max ||e_p|| dx durante lo shaking: {max_ep_shake_R:.2e} m")
print(f"Max deviazione vincolo: {max_dev_d:.2e} m ({(max_dev_d / d_grasp) * 100:.2f}%)")

traj_S = np.array(traj_S)
traj_L = np.array(traj_L)
traj_R = np.array(traj_R)
print("\nSimulazione completata. Generazione dei grafici in corso...")


# --- 7. FUNZIONE HELPER PER IL PLOT ---
def plot_arm(ax, frames, label, color_links, color_tcp, alpha_val=1.0):
    pts = np.array([T[0:3, 3] for T in frames])
    ax.plot(pts[:-1, 0], pts[:-1, 1], pts[:-1, 2], color=color_links, linewidth=2.5,
            marker='o', markerfacecolor='white', markeredgecolor=color_links, markersize=5, alpha=alpha_val)

    T_tcp = frames[-1]
    L7_gripper = 0.15
    w = 0.10
    palm_depth = L7_gripper * 0.5

    gripper_local = np.array([
        [0, -w / 2, 0, 1], [0, -w / 2, -palm_depth, 1],
        [0, w / 2, -palm_depth, 1], [0, w / 2, 0, 1]
    ])
    gripper_global = (T_tcp @ gripper_local.T).T

    ax.plot(gripper_global[:, 0], gripper_global[:, 1], gripper_global[:, 2], color=color_tcp, linewidth=3.0,
            alpha=alpha_val)
    palm_center_global = (T_tcp @ np.array([0, 0, -palm_depth, 1]))[0:3]
    wrist_pos = pts[-2]
    ax.plot([wrist_pos[0], palm_center_global[0]], [wrist_pos[1], palm_center_global[1]],
            [wrist_pos[2], palm_center_global[2]], color=color_tcp, linewidth=3.0, alpha=alpha_val)

    #tcp_pos = pts[-1]
    #ax.text(tcp_pos[0], tcp_pos[1], tcp_pos[2] + 0.25, label, fontsize=9, fontweight='bold',
    #        bbox=dict(facecolor='white', edgecolor='gray', alpha=0.8, boxstyle='round,pad=0.3'), ha='center')


def configure_axes(ax, title):
    ax.set_title(title, fontsize=11, fontweight='bold')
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


    ax.view_init(elev=20, azim=40)


# --- 8. PLOT 1: FASE DI PRESA ---
fig1 = plt.figure(figsize=(10, 8))
ax1 = fig1.add_subplot(111, projection='3d')

frames_R_grasp = compute_kinematics(q_R_grasp, T_0_R)
frames_L_grasp = compute_kinematics(q_L_grasp, T_0_L)

# Disegno bracci in nero
plot_arm(ax1, frames_R_grasp, 'Braccio Destro', color_links='black', color_tcp='dimgray')
plot_arm(ax1, frames_L_grasp, 'Braccio Sinistro', color_links='black', color_tcp='dimgray')

# Disegno Shaker
shaker_height = 0.15
ax1.plot([p_S[0], p_S[0]], [p_S[1], p_S[1]], [p_S[2] - shaker_height/2, p_S[2] + shaker_height/2],
         color='silver', linewidth=15, solid_capstyle='round', alpha=0.9)

# Aggiunta dell'etichetta in alto (offset Z = +0.15)
ax1.text(p_S[0], p_S[1], p_S[2] + 0.15, 'Shaker', fontsize=9, fontweight='bold', ha='center', color='black',
         bbox=dict(facecolor='white', edgecolor='gray', alpha=0.8,))

configure_axes(ax1, 'Task 2: Presa Bimanuale sul Bancone (z=0)')

# --- NUOVA LEGENDA PLOT 1 UNIFORMATA ---
ax1.legend(handles=[
    Line2D([0], [0], color='black', linewidth=2.5, label='Robot Arms'),
    Line2D([0], [0], color='silver', linewidth=5, label='Shaker')
], loc='upper right', fontsize=9, frameon=True, facecolor='white', framealpha=0.9)

plt.tight_layout()
plt.savefig("plot_presa.png", dpi=300, bbox_inches='tight')
print("-> Salvato: plot_presa.png")


# --- 9. PLOT 2: TRAIETTORIA SHAKING ---
fig2 = plt.figure(figsize=(10, 8))
ax2 = fig2.add_subplot(111, projection='3d')

frames_R_lifted = compute_kinematics(q_R_lifted, T_0_R)
frames_L_lifted = compute_kinematics(q_L_lifted, T_0_L)

# Disegno bracci in nero
plot_arm(ax2, frames_R_lifted, 'Braccio Destro', color_links='black', color_tcp='dimgray')
plot_arm(ax2, frames_L_lifted, 'Braccio Sinistro', color_links='black', color_tcp='dimgray')

# Disegno Shaker in quota
ax2.plot([p_S_lift[0], p_S_lift[0]], [p_S_lift[1], p_S_lift[1]], [p_S_lift[2] - shaker_height/2, p_S_lift[2] + shaker_height/2],
         color='silver', linewidth=15, solid_capstyle='round', alpha=0.9)
ax2.text(p_S_lift[0], p_S_lift[1], p_S_lift[2] + 0.12, 'Shaker', fontsize=9, fontweight='bold', ha='center', color='black')

# Plot delle traiettorie
ax2.plot(traj_L[:, 0], traj_L[:, 1], traj_L[:, 2], color='orange', linewidth=2.0, linestyle=':')
ax2.plot(traj_R[:, 0], traj_R[:, 1], traj_R[:, 2], color='orange', linewidth=2.0, linestyle=':')
ax2.plot(traj_S[:, 0], traj_S[:, 1], traj_S[:, 2], color='red', linewidth=2.0, linestyle='--')

configure_axes(ax2, 'Task 2: Traiettoria di Sollevamento e Shaking')

# --- NUOVA LEGENDA PLOT 2 UNIFORMATA ---
ax2.legend(handles=[
    Line2D([0], [0], color='black', linewidth=2.5, label='Robot Arms'),
    Line2D([0], [0], color='silver', linewidth=5, label='Shaker'),
    Line2D([0], [0], color='orange', linewidth=2.0, linestyle=':', label='Traiettoria Robot'),
    Line2D([0], [0], color='red', linewidth=2.0, linestyle='--', label='Traiettoria Shaker')
], loc='upper right', fontsize=9, frameon=True, facecolor='white', framealpha=0.9)

plt.tight_layout()
plt.savefig("plot_shaking.png", dpi=300, bbox_inches='tight')
print("-> Salvato: plot_shaking.png")

plt.show()
