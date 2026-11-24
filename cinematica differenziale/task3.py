import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# --- 1. PARAMETRI DH E SETUP BASE (identici al Task 2) ---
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


def skew(v):
    return np.array([[0, -v[2], v[1]],
                     [v[2], 0, -v[0]],
                     [-v[1], v[0], 0]])


def L_matrix(R_e, R_d):
    """Matrice L dell'errore di orientamento: e_o_dot = L^T w_d - L w_e."""
    L = np.zeros((3, 3))
    for i in range(3):
        L -= 0.5 * skew(R_d[:, i]) @ skew(R_e[:, i])
    return L


def Rx(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


# --- 2. SETUP CONTROLLO CLIK (identico al Task 2) ---
q_L_0 = np.array([-np.pi / 2, -np.pi / 10, 0, -np.pi / 1.7, 0, -np.pi / 4, 0])
q_R_0 = np.array([np.pi / 2, -np.pi / 10, 0, -np.pi / 1.7, 0, -np.pi / 4, 0])

K = np.diag([25, 25, 25, 8, 8, 8])
K_P, K_O = K[0:3, 0:3], K[3:6, 3:6]
k_dls = 0.03
k_n = 0.5
dt = 0.05
N_max = 500
tol_p, tol_o = 5e-3, 5e-3


def clik_step(q, q0_ref, T_base, p_des, R_des, v_ff=np.zeros(6), dt_step=dt):
    """Passo CLIK del Task 2 (feedforward solo lineare, omega_d = 0)."""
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


def clik_step_rot(q, q0_ref, T_base, p_des, R_des, v_d, w_d, dt_step):
    """Passo CLIK del Task 3: feedforward lineare e angolare con matrice L."""
    frames = compute_kinematics(q, T_base)
    T_e = frames[-1]
    p_e, R_e = T_e[0:3, 3], T_e[0:3, 0:3]

    e_p = p_des - p_e
    e_o = orientation_error(R_e, R_des)

    L = L_matrix(R_e, R_des)
    v_lin = v_d + K_P @ e_p
    v_ang = np.linalg.solve(L, L.T @ w_d + K_O @ e_o)
    v_ref = np.concatenate((v_lin, v_ang))

    J = compute_jacobian(frames)
    J_dls = J.T @ np.linalg.inv(J @ J.T + (k_dls ** 2) * np.eye(6))
    w_man = np.sqrt(max(np.linalg.det(J @ J.T), 0.0))

    q_dot = J_dls @ v_ref + (np.eye(7) - J_dls @ J) @ (k_n * (q0_ref - q))
    return q + q_dot * dt_step, np.linalg.norm(e_p), np.linalg.norm(e_o), p_e, T_e, w_man


# --- 3. DATI DI PARTENZA: PRESA, SOLLEVAMENTO E SHAKING (braccio destro, Task 2) ---
print("========================================")
print(" DATI DI PARTENZA: PRESA + SOLLEVAMENTO + SHAKING (dx)")
print("========================================")

r_s = 0.04
p_S = np.array([0.30, 0.0, 0.0])
p_grasp_R = p_S + np.array([0, -r_s, 0])
a_R, s_R = np.array([0, 1, 0]), np.array([0, 0, 1])
n_R = np.cross(s_R, a_R)
R_grasp_R = np.column_stack((n_R, s_R, a_R))

q_R = q_R_0.copy()
for it in range(N_max):
    q_R, ep_R, eo_R, p_eR = clik_step(q_R, q_R_0, T_0_R, p_grasp_R, R_grasp_R)
    if ep_R < tol_p and eo_R < tol_o:
        it_R = it + 1
        break
q_R_grasp = q_R.copy()
T_R_grasp = compute_kinematics(q_R_grasp, T_0_R)[-1]
print(f"Presa dx: {it_R} iterazioni, ||e_p||={ep_R:.2e} m, ||e_o||={eo_R:.2e}")

T_S_0 = np.eye(4)
T_S_0[0:3, 3] = p_S
T_hR_S = np.linalg.inv(T_S_0) @ T_R_grasp
R_hR_S, p_hR_S = T_hR_S[0:3, 0:3], T_hR_S[0:3, 3]

dt_track = 0.005
z_lift, T_lift = 0.55, 1.0
t = 0.0
while t <= T_lift + 1e-9:
    tau = t / T_lift
    sigma = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
    sigma_dot = (30 * tau ** 2 - 60 * tau ** 3 + 30 * tau ** 4) / T_lift
    T_S_t = np.eye(4)
    T_S_t[0:3, 3] = p_S + np.array([0, 0, z_lift * sigma])
    T_des = T_S_t @ T_hR_S
    v_S_t = np.array([0, 0, z_lift * sigma_dot, 0, 0, 0])
    q_R, *_ = clik_step(q_R, q_R_0, T_0_R, T_des[0:3, 3], T_des[0:3, 0:3], v_ff=v_S_t, dt_step=dt_track)
    t += dt_track

p_S_lift = p_S + np.array([0, 0, z_lift])
u_shake = np.array([np.cos(np.pi / 4), 0, np.sin(np.pi / 4)])
A_s, f_s, T_shake = 0.10, 2.0, 2.0
t = 0.0
while t <= T_shake + 1e-9:
    p_S_t = p_S_lift + A_s * np.sin(2 * np.pi * f_s * t) * u_shake
    v_lin = 2 * np.pi * f_s * A_s * np.cos(2 * np.pi * f_s * t) * u_shake
    T_S_t = np.eye(4)
    T_S_t[0:3, 3] = p_S_t
    T_des = T_S_t @ T_hR_S
    v_S_t = np.concatenate((v_lin, np.zeros(3)))
    q_R, *_ = clik_step(q_R, q_R_0, T_0_R, T_des[0:3, 3], T_des[0:3, 0:3], v_ff=v_S_t, dt_step=dt_track)
    t += dt_track

q_R_start = q_R.copy()
T_R_start = compute_kinematics(q_R_start, T_0_R)[-1]
print("q_R a fine shaking [deg]:", [f"{x:.2f}" for x in (np.degrees(q_R_start) + 180) % 360 - 180])
print(f"Posa mano a fine shaking: {np.round(T_R_start[0:3, 3], 4)} m\n")

# --- 4. TASK 3: PARAMETRI DEL VERSAMENTO ---
d_M = 0.10                          # distanza bocca-origine di {S} lungo z_S
d_M_S = np.array([0, 0, d_M])
p_g = np.array([0.40, -0.20, 0.0])  # posizione bicchiere
h_g, r_g = 0.10, 0.04
p_pour = p_g + np.array([0, 0, h_g + 0.08])
p_M0 = p_S_lift + d_M_S             # bocca a fine shaking (R_S = I)
r_axis = np.array([1.0, 0.0, 0.0])  # asse di inclinazione

theta_max = np.radians(100.0)
T_a, T_t, T_hold, T_r = 2.0, 3.0, 1.5, 3.0
t_end = T_a + T_t + T_hold + T_r    # 9.5 s


def sigma_f(tau):
    tau = np.clip(tau, 0.0, 1.0)
    return 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5


def sigma_d(tau):
    tau = np.clip(tau, 0.0, 1.0)
    return 30 * tau ** 2 - 60 * tau ** 3 + 30 * tau ** 4


def reference(t):
    """Restituisce fase, p_M, theta, theta_dot, pM_dot."""
    if t < T_a:
        fase = 1
        s, sd = sigma_f(t / T_a), sigma_d(t / T_a) / T_a
        p_M = p_M0 + s * (p_pour - p_M0)
        pM_dot = sd * (p_pour - p_M0)
        return fase, p_M, 0.0, 0.0, pM_dot
    p_M, pM_dot = p_pour, np.zeros(3)
    t2 = t - T_a
    if t2 < T_t:
        fase = 2
        th = theta_max * sigma_f(t2 / T_t)
        thd = theta_max * sigma_d(t2 / T_t) / T_t
    elif t2 < T_t + T_hold:
        fase, th, thd = 3, theta_max, 0.0
    else:
        fase = 4
        tau = (t2 - T_t - T_hold) / T_r
        th = theta_max * (1 - sigma_f(tau))
        thd = -theta_max * sigma_d(tau) / T_r
    return fase, p_M, th, thd, pM_dot


def hand_reference(t):
    fase, p_M, th, thd, pM_dot = reference(t)
    R_S = Rx(th)
    w_S = thd * r_axis
    p_S_t = p_M - R_S @ d_M_S                          # vincolo di pivot
    v_S = pM_dot - np.cross(w_S, R_S @ d_M_S)          # velocita' della terna oggetto
    p_e_d = p_S_t + R_S @ p_hR_S
    R_e_d = R_S @ R_hR_S
    v_e_d = v_S + np.cross(w_S, R_S @ p_hR_S)          # trasporto rigido
    return fase, p_S_t, R_S, p_e_d, R_e_d, v_e_d, w_S


# --- 5. SIMULAZIONE DEL VERSAMENTO ---
print("========================================")
print(" TASK 3: VERSAMENTO DEL COCKTAIL")
print("========================================")

q_R = q_R_start.copy()
n_steps = int(round(t_end / dt_track))
times, q_hist = [], []
traj_hand, traj_mouth = [], []
ep_hist, eo_hist, w_hist, th_hist, lat_hist, phase_hist = [], [], [], [], [], []

for k in range(n_steps + 1):
    t = k * dt_track
    fase, p_S_t, R_S, p_e_d, R_e_d, v_e_d, w_S = hand_reference(t)

    q_R, ep, eo, p_e, T_e, w_man = clik_step_rot(q_R, q_R_0, T_0_R, p_e_d, R_e_d, v_e_d, w_S, dt_track)

    # terna oggetto effettiva e bocca effettiva
    T_S_eff = T_e @ np.linalg.inv(T_hR_S)
    p_M_eff = T_S_eff[0:3, 3] + T_S_eff[0:3, 0:3] @ d_M_S

    times.append(t)
    q_hist.append(q_R.copy())
    traj_hand.append(p_e.copy())
    traj_mouth.append(p_M_eff.copy())
    ep_hist.append(ep)
    eo_hist.append(eo)
    w_hist.append(w_man)
    th_hist.append(np.degrees(reference(t)[2]))
    lat_hist.append(np.linalg.norm(p_M_eff[0:2] - p_g[0:2]))
    phase_hist.append(fase)

times = np.array(times)
q_hist = np.array(q_hist)
traj_hand, traj_mouth = np.array(traj_hand), np.array(traj_mouth)
ep_hist, eo_hist, w_hist = np.array(ep_hist), np.array(eo_hist), np.array(w_hist)
th_hist, lat_hist, phase_hist = np.array(th_hist), np.array(lat_hist), np.array(phase_hist)

nomi = {1: "Avvicinamento", 2: "Inclinazione", 3: "Versamento", 4: "Raddrizzamento"}
for f in (1, 2, 3, 4):
    m = phase_hist == f
    print(f"Tratto {f} ({nomi[f]:<14}): max ||e_p|| = {ep_hist[m].max():.2e} m, max ||e_o|| = {eo_hist[m].max():.2e}")

mask_pour = times >= T_a
lat_max = lat_hist[mask_pour].max()
print(f"\nMax scostamento laterale bocca-bicchiere (t in [{T_a}, {t_end}] s): {lat_max:.2e} m "
      f"({lat_max / r_g * 100:.2f}% di r_g = {r_g} m)")
i_w = np.argmin(w_hist)
print(f"Manipolabilita' minima w(q) = {w_hist[i_w]:.3e} all'istante t = {times[i_w]:.3f} s")
print(f"Manipolabilita' a inizio task: {w_hist[0]:.3e}")
print(f"Angolo massimo raggiunto: {th_hist.max():.1f} deg")
print(f"Posizione mano a theta_max: {np.round(traj_hand[np.argmax(th_hist)], 4)} m")
print("\nSimulazione completata. Generazione dei grafici in corso...")


# --- 6. FUNZIONI HELPER PER IL PLOT (stile Task 2) ---
def plot_arm(ax, frames, color_links, color_tcp, alpha_val=1.0):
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
    ax.grid(color='lightgray', linestyle='--', linewidth=0.5)
    ax.view_init(elev=20, azim=40)






def draw_shaker(ax, p_S_t, R_S):
    """Shaker come segmento lungo z_S: dal fondo (-0.05) alla bocca (+d_M)."""
    z_S = R_S[:, 2]
    a = p_S_t - 0.05 * z_S
    b = p_S_t + d_M * z_S
    ax.plot([a[0], b[0]], [a[1], b[1]], [a[2], b[2]], color='silver', linewidth=15,
            solid_capstyle='round', alpha=0.9)


def draw_glass(ax):
    phi = np.linspace(0, 2 * np.pi, 60)
    xc = p_g[0] + r_g * np.cos(phi)
    yc = p_g[1] + r_g * np.sin(phi)
    ax.plot(xc, yc, np.full_like(phi, p_g[2]), color='steelblue', linewidth=1.5)
    ax.plot(xc, yc, np.full_like(phi, p_g[2] + h_g), color='steelblue', linewidth=1.5)
    for ang in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        x, y = p_g[0] + r_g * np.cos(ang), p_g[1] + r_g * np.sin(ang)
        ax.plot([x, x], [y, y], [p_g[2], p_g[2] + h_g], color='steelblue', linewidth=1.0, alpha=0.7)


def snapshot(ax, k):
    """Disegna braccio destro (nero), braccio sinistro a riposo, shaker e bicchiere al passo k."""
    frames_R = compute_kinematics(q_hist[k], T_0_R)
    frames_L = compute_kinematics(q_L_0, T_0_L)
    plot_arm(ax, frames_R, color_links='black', color_tcp='dimgray')
    plot_arm(ax, frames_L, color_links='black', color_tcp='dimgray')
    T_S_eff = frames_R[-1] @ np.linalg.inv(T_hR_S)
    draw_shaker(ax, T_S_eff[0:3, 3], T_S_eff[0:3, 0:3])
    draw_glass(ax)


# --- 7. PLOT 1: INIZIO DEL VERSAMENTO (bocca sopra il bicchiere) ---
k_start = int(round(T_a / dt_track))
fig1 = plt.figure(figsize=(10, 8))
ax1 = fig1.add_subplot(111, projection='3d')
snapshot(ax1, k_start)
ax1.text(p_g[0], p_g[1], p_g[2] + h_g + 0.05, 'Bicchiere', fontsize=9, fontweight='bold', ha='center',
         color='black', bbox=dict(facecolor='white', edgecolor='gray', alpha=0.8))
configure_axes(ax1, 'Task 3: Posizionamento della Bocca sopra il Bicchiere')
ax1.legend(handles=[
    Line2D([0], [0], color='black', linewidth=2.5, label='Robot Arms'),
    Line2D([0], [0], color='silver', linewidth=5, label='Shaker'),
    Line2D([0], [0], color='steelblue', linewidth=2.0, label='Bicchiere')
], loc='upper right', fontsize=9, frameon=True, facecolor='white', framealpha=0.9)
plt.tight_layout()
plt.savefig("plot_versamento_start.png", dpi=300, bbox_inches='tight')
print("-> Salvato: plot_versamento_start.png")

# --- 8. PLOT 2: TRAIETTORIA E CONFIGURAZIONE A MASSIMA INCLINAZIONE ---
k_pour = int(round((T_a + T_t + T_hold / 2) / dt_track))
print("q_versamento = np.array([" + ", ".join(f"{x:.6f}" for x in q_hist[k_pour]) + "])")
fig2 = plt.figure(figsize=(10, 8))
ax2 = fig2.add_subplot(111, projection='3d')
snapshot(ax2, k_pour)
ax2.plot(traj_hand[:, 0], traj_hand[:, 1], traj_hand[:, 2], color='orange', linewidth=2.0, linestyle=':')
ax2.plot(traj_mouth[:, 0], traj_mouth[:, 1], traj_mouth[:, 2], color='red', linewidth=2.0, linestyle='--')
configure_axes(ax2, 'Task 3: Traiettoria di Avvicinamento e Versamento')
ax2.legend(handles=[
    Line2D([0], [0], color='black', linewidth=2.5, label='Robot Arms'),
    Line2D([0], [0], color='silver', linewidth=5, label='Shaker'),
    Line2D([0], [0], color='steelblue', linewidth=2.0, label='Bicchiere'),
    Line2D([0], [0], color='orange', linewidth=2.0, linestyle=':', label='Traiettoria Mano'),
    Line2D([0], [0], color='red', linewidth=2.0, linestyle='--', label='Traiettoria Bocca')
], loc='upper right', fontsize=9, frameon=True, facecolor='white', framealpha=0.9)
plt.tight_layout()
plt.savefig("plot_versamento.png", dpi=300, bbox_inches='tight')
print("-> Salvato: plot_versamento.png")

plt.show()