import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# --- 1. PARAMETRI E FUNZIONI CINEMATICHE ---
# Solo d1, d3, d5 e d7 hanno un'estensione fisica secondo il diagramma.
# d2, d4 e d6 DEVONO essere 0 per formare le intersezioni di spalla, gomito e polso.
d1 = 0.10
d3 = 0.35  # Lunghezza braccio
d5 = 0.35  # Lunghezza avambraccio
d7 = 0.15  # Lunghezza pinza

y_offset = 0.45
z_offset = 0.05

def dh_matrix(a, alpha, d, theta):
    return np.array([
        [np.cos(theta), -np.sin(theta) * np.cos(alpha), np.sin(theta) * np.sin(alpha), a * np.cos(theta)],
        [np.sin(theta), np.cos(theta) * np.cos(alpha), -np.cos(theta) * np.sin(alpha), a * np.sin(theta)],
        [0, np.sin(alpha), np.cos(alpha), d],
        [0, 0, 0, 1]
    ])

T_0_L = np.eye(4)
T_0_L[0:3, 3] = [0, y_offset, z_offset]

T_0_R = np.eye(4)
T_0_R[0:3, 3] = [0, -y_offset, z_offset]

def compute_kinematics(q, T_base):
    dh_table = [
        [0, -np.pi / 2, d1, q[0]],
        [0,  np.pi / 2,  0, q[1]],  # Spalla (z0, z1, z2 convergono qui)
        [0, -np.pi / 2, d3, q[2]],  # Braccio
        [0,  np.pi / 2,  0, q[3]],  # Gomito
        [0, -np.pi / 2, d5, q[4]],  # Avambraccio
        [0,  np.pi / 2,  0, q[5]],  # Polso (z4, z5, z6 convergono qui)
        [0,  0,         d7, q[6]]   # Terminale
    ]
    transforms = [T_base]
    T_curr = T_base
    for row in dh_table:
        T_curr = T_curr @ dh_matrix(row[0], row[1], row[2], row[3])
        transforms.append(T_curr)
    return transforms

# Posizione neutra (Home Pose) per pianificazione task
q_L = np.array([-np.pi / 2, -np.pi / 10, 0, -np.pi / 1.7, 0, -np.pi / 4, 0])
q_R = np.array([np.pi / 2, -np.pi / 10, 0, -np.pi / 1.7, 0, -np.pi / 4, 0])

frames_L = compute_kinematics(q_L, T_0_L)
frames_R = compute_kinematics(q_R, T_0_R)

# --- 2. CREAZIONE DEL PLOT ---
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

def plot_arm(frames, label):
    pts = np.array([T[0:3, 3] for T in frames])

    # Disegna i link
    ax.plot(pts[:-1, 0], pts[:-1, 1], pts[:-1, 2], color='black', linewidth=2.5,
            marker='o', markerfacecolor='white', markeredgecolor='black', markersize=5)

    # Disegna esplicitamente gli assi Z (in blu) per verificare l'orientamento
    # Disegna esplicitamente gli assi Z (in blu) per verificare l'orientamento
    for i, T in enumerate(frames[:-1]):
        p = T[0:3, 3]
        z_dir = T[0:3, 2] * 0.12
        ax.plot([p[0], p[0] + z_dir[0]], [p[1], p[1] + z_dir[1]], [p[2], p[2] + z_dir[2]],
                color='blue', linewidth=1.0, zorder=4)

        # Etichette z_i con sfondo bianco semi-trasparente
        ax.text(p[0] + z_dir[0] * 1.1, p[1] + z_dir[1] * 1.1, p[2] + z_dir[2] * 1.1,
                f'z{i}', color='darkblue', fontsize=10, fontweight='bold',
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.7, pad=0.5))

    # Geometria della Pinza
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
            color='dimgray', linewidth=3.0)

    palm_center_global = (T_tcp @ np.array([0, 0, -palm_depth, 1]))[0:3]
    wrist_pos = pts[-2]
    ax.plot([wrist_pos[0], palm_center_global[0]],
            [wrist_pos[1], palm_center_global[1]],
            [wrist_pos[2], palm_center_global[2]], color='dimgray', linewidth=3.0)

    # Testo TCP spostato più in alto rispetto all'utensile
    tcp_pos = pts[-1]
    ax.text(tcp_pos[0], tcp_pos[1], tcp_pos[2] + 0.25, label, fontsize=10, fontweight='bold',
            bbox=dict(facecolor='white', edgecolor='gray', alpha=0.8, boxstyle='round,pad=0.3'),
            ha='center')


plot_arm(frames_L, 'Braccio Sinistro')
plot_arm(frames_R, 'Braccio Destro')

# Marker Bancone
ax.plot([0], [0], [0], marker='s', color='black', markersize=6)
ax.text(0.0, 0, -0.1, 'Centro Bancone', fontsize=9, fontweight='bold', ha='center')

# --- 3. IMPOSTAZIONI GRAFICHE ---
ax.set_title('Dual-Arm Mixologist', fontsize=11, fontweight='bold')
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
    Line2D([0], [0], marker='o', color='black', markerfacecolor='white', markersize=6, label='Giunto'),
    Line2D([0], [0], color='blue', linewidth=1.5, label='Asse di rotazione (Zi)')
]
ax.legend(handles=legend_elements, loc='upper right', fontsize=9, frameon=True, facecolor='white', framealpha=0.9)

plt.savefig("plot_mixologist.png", dpi=300, bbox_inches='tight')

plt.show()
