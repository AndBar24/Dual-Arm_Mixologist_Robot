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


def analyze_manipulability(q, u_dir):
    frames = compute_kinematics(q, T_0_R)
    J = compute_jacobian(frames)
    J_P = J[0:3, :]  # Parte traslazionale (3x7)

    U, s, Vt = np.linalg.svd(J_P)
    sigma_1, sigma_2, sigma_3 = s[0], s[1], s[2]

    w_P = sigma_1 * sigma_2 * sigma_3
    kappa_P = sigma_1 / sigma_3 if sigma_3 > 1e-6 else np.inf

    JJ_P = J_P @ J_P.T
    nu_P = 1.0 / np.sqrt(u_dir.T @ np.linalg.inv(JJ_P) @ u_dir)

    return w_P, sigma_1, sigma_3, kappa_P, nu_P, U, s


# --- CONFIGURAZIONI NOTEVOLI ---
u_shaking = np.array([np.cos(np.radians(45)), 0.0, np.sin(np.radians(45))])

q_riposo = np.array([np.pi / 2, -np.pi / 10, 0, -np.pi / 1.7, 0, -np.pi / 4, 0])  # q_R_0 [rad]
q_saluto = np.array([0.553564, 0.360588, 0.008049, 1.144873, -0.001713, -1.510073, -0.560900])
q_presa = np.array([-1.788514, -2.764087, -2.364146, -1.840586, -2.114695, -1.180515, -2.567280])  # q_R_grasp [rad]
q_lift = np.array([-2.425637, -1.419111, -3.138401, -1.275871, -2.281310, -1.479190, -1.679364])   # q_R_lift [rad]
q_versamento = np.array([4.405424, 4.026354, -2.211336, 5.041376, -0.527541, -1.402321, -3.541463])

configurazioni = [
    ("Riposo $q_R^{(0)}$", q_riposo),
    ("Saluto", q_saluto),
    ("Presa ($z=0$)", q_presa),
    ("Fine sollevamento", q_lift),
    ("Versamento ($\\theta_{max}$)", q_versamento)
]

risultati_tabella = []

fig = plt.figure(figsize=(15, 7))

for idx, (nome, q_conf) in enumerate(configurazioni):
    w_P, s1, s3, kappa_P, nu_P, U, s = analyze_manipulability(q_conf, u_shaking)
    risultati_tabella.append((nome, w_P, s1, s3, kappa_P, nu_P))

    ax = fig.add_subplot(2, 3, idx + 1, projection='3d')

    u = np.linspace(0, 2 * np.pi, 25)
    v = np.linspace(0, np.pi, 25)
    x = np.outer(np.cos(u), np.sin(v))
    y = np.outer(np.sin(u), np.sin(v))
    z = np.outer(np.ones_like(u), np.cos(v))

    for i in range(len(x)):
        for j in range(len(x[0])):
            pt = np.array([x[i, j], y[i, j], z[i, j]])
            pt_scaled = (U @ np.diag(s)) @ pt
            x[i, j], y[i, j], z[i, j] = pt_scaled[0], pt_scaled[1], pt_scaled[2]

    ax.plot_surface(x, y, z, color='royalblue', alpha=0.6, edgecolor='k', linewidth=0.2)
    ax.set_title(nome, fontsize=10, fontweight='bold')
    ax.set_box_aspect([1, 1, 1])

    # Etichette ed esibizione dei tre assi cartesiani
    ax.set_xlabel('X', fontsize=8)
    ax.set_ylabel('Y', fontsize=8)
    ax.set_zlabel('Z', fontsize=8)
    ax.tick_params(axis='both', labelsize=7)

plt.suptitle("Ellissoidi di manipolabilità in velocità (parte traslazionale $J_P$)", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig("plot_manip_velocita.png", dpi=300, bbox_inches='tight')
plt.show()

# --- STAMPA VALORI PER LA TABELLA LATEX ---
print("\n" + "=" * 70)
print("VALORI PER LA TABELLA LATEX DELLA MANIPOLABILITÀ IN VELOCITÀ:")
print("=" * 70 + "\n")

for nome, w_P, s1, s3, kappa_P, nu_P in risultati_tabella:
    print(f"{nome:<28} & {w_P:.3f} & {s1:.3f} & {s3:.3f} & {kappa_P:.3f} & {nu_P:.3f} \\\\")
