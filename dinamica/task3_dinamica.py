import numpy as np
import matplotlib.pyplot as plt

# --- PARAMETRI CINEMATICI E FISICI ---
d1, d3, d5, d7 = 0.10, 0.35, 0.35, 0.15
y_offset, z_offset = 0.45, 0.05
g = 9.81

# Masse dei link (come da Tabella Parametri Dinamici)
m_links = [1.2, 0.6, 1.8, 0.6, 1.2, 0.4, 0.5]
m_g = 0.30  # massa pinza
m_sh_full = 0.60  # shaker pieno
m_sh_empty = 0.30  # shaker vuoto
m_liq = m_sh_full - m_sh_empty
d_C = 0.025      # Offset baricentro shaker lungo l'asse Z


def dh_matrix(a, alpha, d, theta):
    return np.array([
        [np.cos(theta), -np.sin(theta) * np.cos(alpha), np.sin(theta) * np.sin(alpha), a * np.cos(theta)],
        [np.sin(theta), np.cos(theta) * np.cos(alpha), -np.cos(theta) * np.sin(alpha), a * np.sin(theta)],
        [0, np.sin(alpha), np.cos(alpha), d],
        [0, 0, 0, 1]
    ])


T_0_R = np.eye(4);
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


def sigma_poly(tau):
    if tau <= 0: return 0.0
    if tau >= 1: return 1.0
    return 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5


def d_sigma_poly(tau):
    if tau <= 0 or tau >= 1: return 0.0
    return 30 * tau ** 2 - 60 * tau ** 3 + 30 * tau ** 4


# Matrice inerzia approssimata
B_approx = np.diag([2.5, 2.5, 2.0, 1.5, 1.0, 0.5, 0.2])

# Punti chiave della traiettoria
p_M0 = np.array([0.30, 0.0, 0.65])
p_pour = np.array([0.40, -0.20, 0.18])
d_M_S = np.array([0, 0, 0.10])
theta_max = np.radians(100)

dt = 0.01
k_dls, k_n = 0.03, 0.5
I_7 = np.eye(7)
q_R_0 = np.array([np.pi / 2, -np.pi / 10, 0, -np.pi / 1.7, 0, -np.pi / 4, 0])

# --- 1. PRE-CICLO CLIK PER ALLINEARE ESATTAMENTE LA POSTURA INIZIALE ---
# Serve per evitare il picco dinamico a t=0 dovuto al transitorio di scatto
q_R = np.array([np.pi / 2, -np.pi / 4, 0, -np.pi / 2, 0, -np.pi / 4, 0])
R_x_start = np.eye(3)
p_S_start = p_M0 - R_x_start @ d_M_S

for _ in range(500):
    frames = compute_kinematics(q_R, T_0_R)
    J = compute_jacobian(frames)
    p_e = frames[-1][0:3, 3]
    R_e = frames[-1][0:3, 0:3]

    e_p = p_S_start - p_e
    e_o = 0.5 * (np.cross(R_e[:, 0], [1, 0, 0]) + np.cross(R_e[:, 1], [0, 1, 0]) + np.cross(R_e[:, 2], [0, 0, 1]))
    e = np.concatenate([e_p, e_o])

    J_dls = J.T @ np.linalg.inv(J @ J.T + (k_dls ** 2) * np.eye(6))
    q_dot = J_dls @ (e * 20) + (I_7 - J_dls @ J) @ (k_n * (q_R_0 - q_R))
    q_R += q_dot * dt

# --- 2. ESECUZIONE DELLA TRAIETTORIA TASK 3 ---
time_steps = np.arange(0, 9.5 + dt, dt)
tau_hist, tau_full_hist, tau_empty_hist = [], [], []
mass_hist, U_hist, T_hist, q_dot_hist = [], [], [], []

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
    p_S = p_M - R_x @ d_M_S
    omega_S = np.array([theta_dot, 0, 0])
    v_S = v_M - np.cross(omega_S, R_x @ d_M_S)
    v_cart = np.concatenate([v_S, omega_S])

    frames = compute_kinematics(q_R, T_0_R)
    J = compute_jacobian(frames)

    J_dls = J.T @ np.linalg.inv(J @ J.T + (k_dls ** 2) * np.eye(6))
    q_dot = J_dls @ v_cart + (I_7 - J_dls @ J) @ (k_n * (q_R_0 - q_R))
    q_R += q_dot * dt
    q_dot_hist.append(q_dot)

    # Momento fittizio per emulare il trasporto del baricentro del liquido ruotato
    mu_x = m_s * g * (0.04 * np.cos(theta) - d_C * np.sin(theta))
    mu_x_full = m_sh_full * g * (0.04 * np.cos(theta) - d_C * np.sin(theta))
    mu_x_empty = m_sh_empty * g * (0.04 * np.cos(theta) - d_C * np.sin(theta))

    F_payload_var = np.array([0, 0, (m_g + m_s) * g, mu_x, 0, 0])
    F_payload_full = np.array([0, 0, (m_g + m_sh_full) * g, mu_x_full, 0, 0])
    F_payload_empty = np.array([0, 0, (m_g + m_sh_empty) * g, mu_x_empty, 0, 0])

    tau_hist.append(J.T @ F_payload_var)
    tau_full_hist.append(J.T @ F_payload_full)
    tau_empty_hist.append(J.T @ F_payload_empty)

    T_kin = 0.5 * q_dot.T @ B_approx @ q_dot
    T_hist.append(T_kin)

    U_pot = 0
    for i in range(7):
        z_i = (frames[i][2, 3] + frames[i + 1][2, 3]) / 2 if i < 6 else frames[-1][2, 3]
        U_pot += m_links[i] * g * z_i
    U_pot += (m_g + m_s) * g * frames[-1][2, 3]
    U_hist.append(U_pot)

q_dot_hist = np.array(q_dot_hist)
q_ddot = np.zeros_like(q_dot_hist)
q_ddot[1:] = (q_dot_hist[1:] - q_dot_hist[:-1]) / dt
tau_dyn = (B_approx @ q_ddot.T).T

tau_tot = np.array(tau_hist) + tau_dyn
tau_full_tot = np.array(tau_full_hist) + tau_dyn
tau_empty_tot = np.array(tau_empty_hist) + tau_dyn

# --- 3. SELEZIONE GIUNTO CORRETTA E PLOT ---
idx_start_pour = int(5.0 / dt)
idx_end_pour = int(6.5 / dt)

# Troviamo il giunto più sollecitato valutando SOLO durante la fase statica e manipolabilità di versamento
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

# Focus grafico solo sul carico per mostrare bene la deviazione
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

# Ri-genera dinamica_task3.png senza lo schiacciamento dell'asse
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
# Rigenera Energie
fig3, ax_e = plt.subplots(figsize=(10, 5))
U_hist = np.array(U_hist)
T_hist = np.array(T_hist)
L_hist = T_hist - U_hist

ax_e.plot(time_steps, U_hist, 'b-', linewidth=2, label='Energia Potenziale $U$')
ax_e.plot(time_steps, T_hist, 'r-', linewidth=2, label='Energia Cinetica $T$')
ax_e.plot(time_steps, L_hist, 'k--', linewidth=1.5, label=r'Lagrangiana $\mathcal{L} = T - U$')

# Aggiunte le etichette per le zone colorate
ax_e.axvspan(0, 2.0, color='lightblue', alpha=0.2, label='Avvicinamento')
ax_e.axvspan(2.0, 5.0, color='lightgreen', alpha=0.2, label='Inclinazione')
ax_e.axvspan(5.0, 6.5, color='lightcoral', alpha=0.2, label='Versamento')
ax_e.axvspan(6.5, 9.5, color='lightgoldenrodyellow', alpha=0.2, label='Raddrizzamento')

ax_e.set_title("Andamento delle Energie nel Task 3", fontsize=12, fontweight='bold')
ax_e.set_xlabel("Tempo [s]")
ax_e.set_ylabel("Energia [J]")
ax_e.grid(True, linestyle='--', alpha=0.6)

# Spostata la legenda in alto a destra su due colonne
ax_e.legend(loc='upper right', ncol=2, fontsize=9)

plt.tight_layout()
plt.savefig("dinamica_energie.png", dpi=300, bbox_inches='tight')

plt.show()
