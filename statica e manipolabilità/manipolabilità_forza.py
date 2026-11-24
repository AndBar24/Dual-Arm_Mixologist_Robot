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

tau_max = 50.0  # Coppia massima nominale di progetto degli attuatori [Nm]
carico_richiesto_presapica = 6.8  # Carico verticale massimo stimato nei task [N]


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


def analyze_force_manipulability(q, u_dir):
    frames = compute_kinematics(q, T_0_R)
    J = compute_jacobian(frames)
    J_P = J[0:3, :]  # Parte traslazionale (3x7)

    # Per l'ellissoide in forza, la matrice chiave è J_P * J_P^T
    JJ_P = J_P @ J_P.T

    # Forza massima esercitabile lungo u_dir (es. e_z): phi_P(u) = [ u^T (J_P J_P^T) u ]^{-1/2}
    phi_P_u = 1.0 / np.sqrt(u_dir.T @ JJ_P @ u_dir)

    # SVD di JJ_P per ottenere i semiassi dell'ellissoide di forza (inversamente proporzionali a s_i di J_P)
    U, s, Vt = np.linalg.svd(JJ_P)
    # s contiene gli autovalori di JJ_P (che sono i quadrati dei valori singolari di J_P)
    semiassi_forza = np.sqrt(s)

    return phi_P_u, semiassi_forza, U


# --- CONFIGURAZIONI NOTEVOLI RICHIESTE DAL TASK ---
e_z = np.array([0.0, 0.0, 1.0])  # Direzione verticale

q_presa = np.array([-1.788514, -2.764087, -2.364146, -1.840586, -2.114695, -1.180515, -2.567280])  # q_R_grasp [rad]
q_lift = np.array([-2.425637, -1.419111, -3.138401, -1.275871, -2.281310, -1.479190, -1.679364])   # q_R_lift [rad]
q_versamento = np.array([4.405424, 4.026354, -2.211336, 5.041376, -0.527541, -1.402321, -3.541463])

configurazioni = [
    ("Presa ($z=0$)", q_presa),
    ("Fine sollevamento", q_lift),
    ("Versamento ($\\theta_{max}$)", q_versamento)
]

risultati_tabella = []

fig = plt.figure(figsize=(15, 5))

for idx, (nome, q_conf) in enumerate(configurazioni):
    phi_P_ez, semiassi, U = analyze_force_manipulability(q_conf, e_z)
    forza_effettiva = tau_max * phi_P_ez
    margine = forza_effettiva - carico_richiesto_presapica

    risultati_tabella.append((nome, phi_P_ez, forza_effettiva, margine))

    # Subplot 3D per l'ellissoide di forza
    ax = fig.add_subplot(1, 3, idx + 1, projection='3d')

    # Riduzione del font delle tacche degli assi cartesiani
    ax.tick_params(axis='both', labelsize=7)

    u = np.linspace(0, 2 * np.pi, 25)
    v = np.linspace(0, np.pi, 25)
    x = np.outer(np.cos(u), np.sin(v))
    y = np.outer(np.sin(u), np.sin(v))
    z = np.outer(np.ones_like(u), np.cos(v))

    # Per l'ellissoide in forza, i semiassi sono proporzionali a s_i (senza invertire qui, poiché JJ_P è già la matrice corretta)
    for i in range(len(x)):
        for j in range(len(x[0])):
            pt = np.array([x[i, j], y[i, j], z[i, j]])
            pt_scaled = (U @ np.diag(semiassi)) @ pt
            x[i, j], y[i, j], z[i, j] = pt_scaled[0], pt_scaled[1], pt_scaled[2]

    ax.plot_surface(x, y, z, color='tomato', alpha=0.6, edgecolor='k', linewidth=0.2)
    ax.set_title(nome, fontsize=10, fontweight='bold')
    ax.set_box_aspect([1, 1, 1])

    ax.set_xlabel('X', fontsize=8)
    ax.set_ylabel('Y', fontsize=8)
    ax.set_zlabel('Z', fontsize=8)

    lim = max(semiassi) * 1.1 if max(semiassi) > 0 else 1.0
    ax.quiver(0, 0, 0, lim, 0, 0, color='r', alpha=0.9, arrow_length_ratio=0.15)
    ax.quiver(0, 0, 0, 0, lim, 0, color='g', alpha=0.9, arrow_length_ratio=0.15)
    ax.quiver(0, 0, 0, 0, 0, lim, color='b', alpha=0.9, arrow_length_ratio=0.15)

plt.suptitle("Ellissoidi di manipolabilità in forza (parte traslazionale $J_P J_P^T$)", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig("plot_manip_forza.png", dpi=300, bbox_inches='tight')
plt.show()

# --- STAMPA VALORI PER LA TABELLA LATEX ---
print("\n" + "=" * 70)
print("VALORI PER LA TABELLA LATEX DEL MARGINE DI FORZA:")
print("=" * 70 + "\n")

for nome, phi_ez, forza_eff, marg in risultati_tabella:
    print(f"{nome:<28} & {phi_ez:.3f} & {forza_eff:.3f} & +{marg:.3f} N \\\\")
