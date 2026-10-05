import numpy as np
import matplotlib.pyplot as plt

# --- PARAMETRI CINEMATICI E FISICI ---
d1 = 0.10
d3 = 0.35
d5 = 0.35
d7 = 0.15

y_offset = 0.45
z_offset = 0.05

m_S = 0.60  # massa totale shaker + liquido in kg
m_g = 0.30  # massa della pinza in kg
g = 9.81    # accelerazione di gravità

# Basi dei due bracci
T_0_R = np.eye(4)
T_0_R[0:3, 3] = [0, -y_offset, z_offset]

T_0_L = np.eye(4)
T_0_L[0:3, 3] = [0, y_offset, z_offset]

# Accelerazioni del task (m/s^2) [x, y, z]
a_grasp = np.array([0.0, 0.0, 0.0])          # Statica (z=0)
a_lift  = np.array([0.0, 0.0, 3.17])         # Sollevamento (accelerazione verticale)
a_shake = np.array([3.35, 0.0, 3.35])        # Shaking (accelerazione diagonale nel piano XZ)

def dh_matrix(a, alpha, d, theta):
    return np.array([
        [np.cos(theta), -np.sin(theta) * np.cos(alpha), np.sin(theta) * np.sin(alpha), a * np.cos(theta)],
        [np.sin(theta),  np.cos(theta) * np.cos(alpha), -np.cos(theta) * np.sin(alpha), a * np.sin(theta)],
        [0,             np.sin(alpha),                  np.cos(alpha),                  d],
        [0,             0,                              0,                              1]
    ])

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

def compute_gamma_e(a_S):
    """
    Calcola il carico per singolo braccio applicando il taglio fittizio (catena chiusa).
    Metà carico dello shaker + peso della pinza.
    """
    gravita = np.array([0, 0, g])
    forza_shaker = m_S * (gravita + a_S)
    forza_pinza = m_g * gravita

    # Ripartizione simmetrica (0.5) del carico dell'oggetto
    f_tot = 0.5 * forza_shaker + forza_pinza
    return np.array([f_tot[0], f_tot[1], f_tot[2], 0, 0, 0])

# --- DEFINIZIONE DELLE POSTURE NELLE 3 FASI ---
q_R_grasp = np.array([np.pi / 2, np.pi / 4, 0, -np.pi / 1.5, 0, -np.pi / 6, 0])
q_L_grasp = np.array([-np.pi / 2, np.pi / 4, 0, -np.pi / 1.5, 0, -np.pi / 6, 0])

q_R_lift = np.array([np.pi / 2, -np.pi / 8, 0, -np.pi / 2, 0, -np.pi / 8, 0])
q_L_lift = np.array([-np.pi / 2, -np.pi / 8, 0, -np.pi / 2, 0, -np.pi / 8, 0])

q_R_shake = np.array([np.pi / 2, -np.pi / 6, 0, -np.pi / 2.5, 0, -np.pi / 6, 0])
q_L_shake = np.array([-np.pi / 2, -np.pi / 6, 0, -np.pi / 2.5, 0, -np.pi / 6, 0])

fasi = [
    ("Presa ($z=0$)", q_L_grasp, q_R_grasp, a_grasp),
    ("Fine sollevamento", q_L_lift, q_R_lift, a_lift),
    ("Picco shaking", q_L_shake, q_R_shake, a_shake)
]

risultati = []
dati_plot_L = []
dati_plot_R = []
residui_null_space = []

# --- CALCOLO STATICO PER OGNI FASE ---
I_7 = np.eye(7)
for nome_fase, q_L, q_R, a_S in fasi:

    gamma_e = compute_gamma_e(a_S)

    # Braccio Sinistro
    frames_L = compute_kinematics(q_L, T_0_L)
    J_L = compute_jacobian(frames_L)
    tau_L = J_L.T @ gamma_e
    J_L_pinv = np.linalg.pinv(J_L)
    res_L = np.linalg.norm((I_7 - J_L_pinv @ J_L) @ tau_L)
    residui_null_space.append(res_L)

    # Braccio Destro
    frames_R = compute_kinematics(q_R, T_0_R)
    J_R = compute_jacobian(frames_R)
    tau_R = J_R.T @ gamma_e
    J_R_pinv = np.linalg.pinv(J_R)
    res_R = np.linalg.norm((I_7 - J_R_pinv @ J_R) @ tau_R)
    residui_null_space.append(res_R)

    risultati.append((nome_fase, "L", tau_L))
    risultati.append((nome_fase, "R", tau_R))

    dati_plot_L.append(tau_L)
    dati_plot_R.append(tau_R)

# --- 1. PLOT GRAFICO (Layout verticale a 3 righe proporzionate) ---
labels = [f'$q_{i}$' for i in range(1, 8)]
x = np.arange(len(labels))
width = 0.35

# Creiamo una figura con 3 righe e 1 colonna, ben bilanciata in altezza
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(9, 12))

# Pannello 1: Presa a terra
ax1.bar(x - width / 2, dati_plot_L[0], width, label='Braccio Sinistro (L)', color='#1f77b4')
ax1.bar(x + width / 2, dati_plot_R[0], width, label='Braccio Destro (R)', color='#ff7f0e')
ax1.set_title('Coppie Statiche - Presa a terra', fontweight='bold')
ax1.set_ylabel('Coppia $\\tau$ [Nm]')
ax1.set_xticks(x)
ax1.set_xticklabels(labels)
ax1.legend(loc='upper right')
ax1.grid(axis='y', linestyle='--', alpha=0.7)

# Pannello 2: Sollevamento
ax2.bar(x - width / 2, dati_plot_L[1], width, label='Braccio Sinistro (L)', color='#1f77b4')
ax2.bar(x + width / 2, dati_plot_R[1], width, label='Braccio Destro (R)', color='#ff7f0e')
ax2.set_title('Coppie Quasi-Statiche - Fine Sollevamento', fontweight='bold')
ax2.set_ylabel('Coppia $\\tau$ [Nm]')
ax2.set_xticks(x)
ax2.set_xticklabels(labels)
ax2.legend(loc='upper right')
ax2.grid(axis='y', linestyle='--', alpha=0.7)

# Pannello 3: Shaking
ax3.bar(x - width / 2, dati_plot_L[2], width, label='Braccio Sinistro (L)', color='#1f77b4')
ax3.bar(x + width / 2, dati_plot_R[2], width, label='Braccio Destro (R)', color='#ff7f0e')
ax3.set_title('Coppie Quasi-Statiche - Picco Shaking', fontweight='bold')
ax3.set_ylabel('Coppia $\\tau$ [Nm]')
ax3.set_xlabel('Giunti', fontweight='bold')
ax3.set_xticks(x)
ax3.set_xticklabels(labels)
ax3.legend(loc='upper right')
ax3.grid(axis='y', linestyle='--', alpha=0.7)

plt.tight_layout()
plt.savefig("plot_statica_task2.png", dpi=300, bbox_inches='tight')
plt.show()


# --- 2. STAMPA A VIDEO DEI RISULTATI ---
max_residuo = np.max(residui_null_space)
print("\n" + "=" * 60)
print(f"VERIFICA MATEMATICA: Residuo massimo null-space = {max_residuo:.2e}")
print("=" * 60 + "\n")

print("VALORI PER LA TABELLA LATEX (copia e incolla):\n")

last_istante = ""
for istante, braccio, tau_array in risultati:
    label_istante = istante if istante != last_istante else ""
    values = " & ".join([f"{val:.3f}" for val in tau_array])
    print(f"{label_istante:<20} & {braccio} & {values} \\\\")
    last_istante = istante
