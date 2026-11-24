import numpy as np
import matplotlib.pyplot as plt

# --- PARAMETRI CINEMATICI E FISICI ---
d1, d3, d5, d7 = 0.10, 0.35, 0.35, 0.15
y_offset, z_offset = 0.45, 0.05
g = 9.81

m_g = 0.30  # massa pinza
m_sh_full = 0.60  # shaker pieno
m_sh_empty = 0.30  # shaker vuoto
m_liq = m_sh_full - m_sh_empty
d_C = 0.025  # Offset baricentro shaker lungo l'asse Z

# --- PARAMETRI DINAMICI DEI LINK (Tabella 7.1 della tesi) ---
# tipo: 'cyl' = cilindro omogeneo (asse lungo z_{i-1}), 'sph' = modulo sferico
r_m = 0.04
link_params = [
    # tipo,  massa [kg], lunghezza d_i [m], raggio [m]
    ('cyl', 1.2, d1, 0.04),  # link 1: supporto spalla
    ('sph', 0.6, 0.0, r_m),  # link 2: modulo sferico spalla
    ('cyl', 1.8, d3, 0.04),  # link 3: braccio
    ('sph', 0.6, 0.0, r_m),  # link 4: modulo sferico gomito
    ('cyl', 1.2, d5, 0.04),  # link 5: avambraccio
    ('sph', 0.4, 0.0, r_m),  # link 6: modulo sferico polso
    ('cyl', 0.5, d7, 0.03),  # link 7: mano e pinza
]


def link_inertia_tensor(kind, m, d, r):
    """Tensore d'inerzia nel baricentro, in una terna con z lungo l'asse del link."""
    if kind == 'cyl':
        I_ax = 0.5 * m * r ** 2
        I_tr = m / 12.0 * (3 * r ** 2 + d ** 2)
        return np.diag([I_tr, I_tr, I_ax])
    return (2.0 / 5.0) * m * r ** 2 * np.eye(3)


def dh_matrix(a, alpha, d, theta):
    return np.array([
        [np.cos(theta), -np.sin(theta) * np.cos(alpha), np.sin(theta) * np.sin(alpha), a * np.cos(theta)],
        [np.sin(theta), np.cos(theta) * np.cos(alpha), -np.cos(theta) * np.sin(alpha), a * np.sin(theta)],
        [0, np.sin(alpha), np.cos(alpha), d],
        [0, 0, 0, 1]
    ])


T_0_R = np.eye(4)
T_0_R[0:3, 3] = [0, -y_offset, z_offset]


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


def link_coms(frames):
    """Baricentri dei 7 link: punto medio tra O_{i-1} e O_i."""
    return [0.5 * (frames[i - 1][0:3, 3] + frames[i][0:3, 3]) for i in range(1, 8)]


# --- MATRICE DI INERZIA REALE B(q) (eq. 7.7 + eq. 7.13 della tesi) ---
def compute_inertia_matrix(frames, J, m_load):
    """
    B(q) = sum_i [ m_i J_P^(li)T J_P^(li) + J_O^(li)T R_i I_i R_i^T J_O^(li) ] + m_load J_P^T J_P

    Il link i va da O_{i-1} a O_i con asse lungo z_{i-1}; baricentro a metà segmento.
    Il link i è mosso solo dai giunti 1..i. Il carico (pinza + shaker) è una massa
    puntiforme in p_e, senza inerzia rotazionale (quasi-statico rispetto a m_p(t)).
    """
    B = np.zeros((7, 7))
    coms = link_coms(frames)
    for i in range(1, 8):
        kind, m, d, r = link_params[i - 1]
        p_li = coms[i - 1]
        R_i = frames[i - 1][0:3, 0:3]
        I_i = link_inertia_tensor(kind, m, d, r)

        J_P = np.zeros((3, 7))
        J_O = np.zeros((3, 7))
        for j in range(i):
            z_j = frames[j][0:3, 2]
            p_j = frames[j][0:3, 3]
            J_P[:, j] = np.cross(z_j, p_li - p_j)
            J_O[:, j] = z_j

        B += m * J_P.T @ J_P + J_O.T @ (R_i @ I_i @ R_i.T) @ J_O

    J_P_e = J[0:3, :]
    B += m_load * J_P_e.T @ J_P_e
    return B


def sigma_poly(tau):
    if tau <= 0: return 0.0
    if tau >= 1: return 1.0
    return 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5


def d_sigma_poly(tau):
    if tau <= 0 or tau >= 1: return 0.0
    return 30 * tau ** 2 - 60 * tau ** 3 + 30 * tau ** 4


# Punti chiave della traiettoria
p_M0 = np.array([0.30, 0.0, 0.65])
p_pour = np.array([0.40, -0.20, 0.18])
d_M_S = np.array([0, 0, 0.10])
theta_max = np.radians(100)

dt = 0.01
k_dls, k_n = 0.03, 0.5
I_7 = np.eye(7)

# --- POSTURA INIZIALE DEL BRACCIO DESTRO (fine Task 2) ---
q_R_current = np.array([-2.425637, -1.419111, -3.138401, -1.275871, -2.281310, -1.479190, -1.679364])
q_R = q_R_current.copy()
# Postura di riferimento per il moto nel nullo: la stessa di partenza (altrimenti il
# termine k_n*(q_R_0 - q_R) trascinerebbe il braccio verso la vecchia posa di riposo).
q_R_0 = q_R_current.copy()

# --- ESECUZIONE DELLA TRAIETTORIA TASK 3 ---
time_steps = np.arange(0, 9.5 + dt, dt)
tau_hist, tau_full_hist, tau_empty_hist = [], [], []
mass_hist, U_hist, T_hist, q_dot_hist, B_hist = [], [], [], [], []

for t in time_steps:
    if t <= 2.0:
        tau = t / 2.0
        p_M = p_M0 + sigma_poly(tau) * (p_pour - p_M0)
        v_M = (d_sigma_poly(tau) / 2.0) * (p_pour - p_M0)
        theta, theta_dot = 0.0, 0.0
        m_s = m_sh_full

    elif t <= 5.0:
        tau = (t - 2.0) / 3.0
        p_M = p_pour
        v_M = np.zeros(3)
        theta = theta_max * sigma_poly(tau)
        theta_dot = (theta_max / 3.0) * d_sigma_poly(tau)
        m_s = m_sh_full

    elif t <= 6.5:
        tau = (t - 5.0) / 1.5
        p_M = p_pour
        v_M = np.zeros(3)
        theta, theta_dot = theta_max, 0.0
        m_s = m_sh_empty + m_liq * (1 - sigma_poly(tau))

    else:
        tau = (t - 6.5) / 3.0
        p_M = p_pour
        v_M = np.zeros(3)
        theta = theta_max * (1 - sigma_poly(tau))
        theta_dot = -(theta_max / 3.0) * d_sigma_poly(tau)
        m_s = m_sh_empty

    mass_hist.append(m_s)

    R_x = np.array([[1, 0, 0], [0, np.cos(theta), -np.sin(theta)], [0, np.sin(theta), np.cos(theta)]])
    omega_S = np.array([theta_dot, 0, 0])
    v_S = v_M - np.cross(omega_S, R_x @ d_M_S)
    v_cart = np.concatenate([v_S, omega_S])

    frames = compute_kinematics(q_R, T_0_R)
    J = compute_jacobian(frames)

    # B(q) reale nella postura corrente, con il carico (pinza + shaker) variabile nel tempo
    B_q = compute_inertia_matrix(frames, J, m_g + m_s)
    B_hist.append(B_q)

    J_dls = J.T @ np.linalg.inv(J @ J.T + (k_dls ** 2) * np.eye(6))
    q_dot = J_dls @ v_cart + (I_7 - J_dls @ J) @ (k_n * (q_R_0 - q_R))
    q_dot_hist.append(q_dot)

    # Momento per emulare il trasporto del baricentro del liquido ruotato
    mu_x = m_s * g * (0.04 * np.cos(theta) - d_C * np.sin(theta))
    mu_x_full = m_sh_full * g * (0.04 * np.cos(theta) - d_C * np.sin(theta))
    mu_x_empty = m_sh_empty * g * (0.04 * np.cos(theta) - d_C * np.sin(theta))

    F_payload_var = np.array([0, 0, (m_g + m_s) * g, mu_x, 0, 0])
    F_payload_full = np.array([0, 0, (m_g + m_sh_full) * g, mu_x_full, 0, 0])
    F_payload_empty = np.array([0, 0, (m_g + m_sh_empty) * g, mu_x_empty, 0, 0])

    tau_hist.append(J.T @ F_payload_var)
    tau_full_hist.append(J.T @ F_payload_full)
    tau_empty_hist.append(J.T @ F_payload_empty)

    # Energia cinetica con B(q) reale; energia potenziale con i baricentri reali dei link
    T_hist.append(0.5 * q_dot @ B_q @ q_dot)

    U_pot = sum(link_params[i][1] * g * com[2] for i, com in enumerate(link_coms(frames)))
    U_pot += (m_g + m_s) * g * frames[-1][2, 3]
    U_hist.append(U_pot)

    q_R = q_R + q_dot * dt

q_dot_hist = np.array(q_dot_hist)
B_hist = np.array(B_hist)  # (N, 7, 7)

# Verifica: B simmetrica e definita positiva
sym_err = max(np.linalg.norm(Bk - Bk.T) for Bk in B_hist)
min_eig = min(np.linalg.eigvalsh(0.5 * (Bk + Bk.T)).min() for Bk in B_hist)
print(f"max ||B - B^T|| = {sym_err:.2e}, min autovalore B = {min_eig:.4e}")

q_ddot = np.zeros_like(q_dot_hist)
q_ddot[1:] = (q_dot_hist[1:] - q_dot_hist[:-1]) / dt
tau_dyn = np.einsum('kij,kj->ki', B_hist, q_ddot)

tau_tot = np.array(tau_hist) + tau_dyn
tau_full_tot = np.array(tau_full_hist) + tau_dyn
tau_empty_tot = np.array(tau_empty_hist) + tau_dyn

# --- SELEZIONE GIUNTO E PLOT ---
idx_start_pour = int(5.0 / dt)
idx_end_pour = int(6.5 / dt)

# Giunto più sollecitato all'inizio del versamento
most_stressed_joint = np.argmax(np.abs(tau_tot[idx_start_pour]))

error_tau = np.abs(tau_full_tot[idx_start_pour:idx_end_pour, most_stressed_joint] - tau_tot[
    idx_start_pour:idx_end_pour, most_stressed_joint])
max_error_nm = np.max(error_tau)

print(f"\n---> ERRORE DA INSERIRE NELLA TESI [XX]: {max_error_nm:.2f} Nm sul giunto q_{most_stressed_joint + 1} <---\n")

fig2, (ax_m, ax_tau) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

ax_m.plot(time_steps, mass_hist, 'k-', linewidth=2)
ax_m.set_ylabel(r"Massa $m_p(t)$ [kg]")
ax_m.set_title("(a) Evoluzione della massa trasportata", fontsize=11, fontweight='bold')
ax_m.grid(True, linestyle='--', alpha=0.6)

ax_tau.plot(time_steps, tau_tot[:, most_stressed_joint], 'r-', linewidth=2.5, label='Carico variabile $m_p(t)$')
ax_tau.plot(time_steps, tau_full_tot[:, most_stressed_joint], 'b--', linewidth=1.5, label='Carico costante (Pieno)')
ax_tau.plot(time_steps, tau_empty_tot[:, most_stressed_joint], 'g--', linewidth=1.5, label='Carico costante (Vuoto)')

ax_tau.set_ylabel(r"Coppia $\tau$ [Nm]")
ax_tau.set_xlabel("Tempo [s]")
ax_tau.set_title(f"(b) Confronto coppie sul giunto più sollecitato ($q_{most_stressed_joint + 1}$)", fontsize=11,
                 fontweight='bold')
ax_tau.legend()
ax_tau.grid(True, linestyle='--', alpha=0.6)

ax_m.axvspan(5.0, 6.5, color='lightcoral', alpha=0.2)
ax_tau.axvspan(5.0, 6.5, color='lightcoral', alpha=0.2)

plt.tight_layout()
plt.savefig("dinamica_task3_payload.png", dpi=300, bbox_inches='tight')

# dinamica_task3.png
fig, ax = plt.subplots(figsize=(10, 5))
colors = plt.cm.tab10(np.linspace(0, 1, 7))
labels = [f'$q_{i}$' for i in range(1, 8)]

for i in range(7):
    ax.plot(time_steps, tau_tot[:, i], color=colors[i], linewidth=1.5, label=labels[i])

ax.axvspan(0, 2.0, color='lightblue', alpha=0.3, label='Avvicinamento')
ax.axvspan(2.0, 5.0, color='lightgreen', alpha=0.3, label='Inclinazione')
ax.axvspan(5.0, 6.5, color='lightcoral', alpha=0.3, label='Versamento')
ax.axvspan(6.5, 9.5, color='lightgoldenrodyellow', alpha=0.3, label='Raddrizzamento')

ax.set_title("Coppie totali ai giunti del braccio destro (Task 3)", fontsize=12, fontweight='bold')
ax.set_xlabel("Tempo [s]")
ax.set_ylabel(r"Coppia $\tau$ [Nm]")
ax.grid(True, linestyle='--', alpha=0.6)
ax.legend(loc='upper right', ncol=2, fontsize=9)
plt.tight_layout()
plt.savefig("dinamica_task3.png", dpi=300, bbox_inches='tight')

# Energie
fig3, ax_e = plt.subplots(figsize=(10, 5))
U_hist = np.array(U_hist)
T_hist = np.array(T_hist)
L_hist = T_hist - U_hist

ax_e.plot(time_steps, U_hist, 'b-', linewidth=2, label='Energia Potenziale $U$')
ax_e.plot(time_steps, T_hist, 'r-', linewidth=2, label='Energia Cinetica $T$')
ax_e.plot(time_steps, L_hist, 'k--', linewidth=1.5, label=r'Lagrangiana $\mathcal{L} = T - U$')

ax_e.axvspan(0, 2.0, color='lightblue', alpha=0.2, label='Avvicinamento')
ax_e.axvspan(2.0, 5.0, color='lightgreen', alpha=0.2, label='Inclinazione')
ax_e.axvspan(5.0, 6.5, color='lightcoral', alpha=0.2, label='Versamento')
ax_e.axvspan(6.5, 9.5, color='lightgoldenrodyellow', alpha=0.2, label='Raddrizzamento')

ax_e.set_title("Andamento delle Energie nel Task 3", fontsize=12, fontweight='bold')
ax_e.set_xlabel("Tempo [s]")
ax_e.set_ylabel("Energia [J]")
ax_e.grid(True, linestyle='--', alpha=0.6)
ax_e.legend(loc='upper right', ncol=2, fontsize=9)

plt.tight_layout()
plt.savefig("dinamica_energie.png", dpi=300, bbox_inches='tight')

plt.show()